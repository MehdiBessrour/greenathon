#!/bin/bash
# 97_queue_night.sh — file GPU de la nuit (version 5). Toutes les décisions se font sur la VAL :
#  1) mini-tuning Optuna (13_tune.py : référence par défaut + 12 essais de 10 epochs, objectif VAL)
#  2) sam2cp_s0 : P3 méthode 2, copier-coller SAM 2 des classes faibles (données : 15_sam2_copypaste.py),
#     réglages par défaut, 60 epochs, graine 0
#  3) run "final_<variante>_e120" (120 epochs, patience 30) : variante de données à la meilleure moyenne VAL
#     (baseline / sam2 / sam2_strict / sam2cp) ; hyperparamètres du tuning SEULEMENT s'ils battent la
#     référence de > 0.01 ET que le tuning a été fait sur cette variante
#  4) sam2cp_s1 si sam2cp_s0 val > moyenne baseline + 2 sd et qu'on peut finir avant ~05h30
#  5) yolo26n_s1 s'il reste au moins 1h15 avant 06h00
#  Le TEST n'est jamais utilisé pour choisir : il sert seulement au rapport final.
cd /home/raki/Desktop/grenathon1.0
PY=work/.venv_cu124/bin/python
LOG=work/runs/queue.log
echo "$(date) file de nuit v5 : début (tuning -> sam2cp_s0 -> final -> sam2cp_s1? -> yolo26n_s1?)" >> $LOG

lancer () {   # $1 = nom de config (work/configs/$1.yaml)
  mkdir -p work/runs/$1
  $PY work/scripts/05_train.py work/configs/$1.yaml > work/runs/$1/train.log 2>&1
  rc=$?; echo "$(date) entraînement $1 code=$rc" >> $LOG
  for sp in val test; do
    $PY work/scripts/06_eval.py work/runs/$1/weights/best.pt $sp > work/runs/$1/eval_$sp.log 2>&1
    rc=$?; echo "$(date) eval $1 $sp code=$rc" >> $LOG
  done
  $PY work/scripts/07_export_coco.py work/runs/$1/weights/best.pt test > work/runs/$1/export_coco.log 2>&1
  rc=$?; echo "$(date) export COCO $1 code=$rc" >> $LOG
  python3 work/scripts/11_compare_runs.py > /dev/null 2>&1
}

val_map () {
  python3 -c "import json
try: print(json.load(open('work/runs/$1/record.json'))['eval']['val']['mask_mAP50_95'])
except Exception: print(0)"
}

minutes_avant () {   # minutes restantes avant HH:MM (le lendemain matin)
  python3 -c "import datetime as d
n=d.datetime.now(); t=n.replace(hour=$1, minute=$2, second=0, microsecond=0)
t = t + d.timedelta(days=1) if t < n and n.hour >= 12 else t
print(int((t-n).total_seconds()//60))"
}

# 1) Mini-tuning (environ 2 h)
$PY work/scripts/13_tune.py --trials 12 --epochs 10 > work/runs/tune.log 2>&1
rc=$?; echo "$(date) mini-tuning code=$rc" >> $LOG

# 2) SAM 2 copier-coller (données prêtes ; reconstruites si absentes)
[ -f work/data/balanced_sam2cp/data.yaml ] || $PY work/scripts/15_sam2_copypaste.py >> $LOG 2>&1
lancer sam2cp_s0

# 3) Variante de données pour le run final (moyenne VAL des graines)
VAR=$(python3 - 2>>$LOG <<'PYEOF'
import json, glob, re, statistics, sys
groups = {"baseline": r"^baseline_s\d+$", "sam2": r"^sam2_s\d+$", "sam2_strict": r"^sam2_strict_s\d+$",
          "sam2cp": r"^sam2cp_s\d+$"}
means = {}
for g, pat in groups.items():
    v = []
    for f in glob.glob("work/runs/*/record.json"):
        if re.match(pat, f.split("/")[-2]):
            try: v.append(json.load(open(f))["eval"]["val"]["mask_mAP50_95"])
            except Exception: pass
    if v: means[g] = statistics.mean(v)
best = max(means, key=means.get) if means else "baseline"
print(best)
print("val moyennes : " + ", ".join("%s=%.4f" % kv for kv in means.items()), file=sys.stderr)
PYEOF
)
echo "$(date) variante retenue pour le run final : $VAR" >> $LOG
python3 - "$VAR" >> $LOG 2>&1 <<'PYEOF'
import json, sys, datetime, yaml
var = sys.argv[1]
cfg = yaml.safe_load(open("work/configs/%s_s0.yaml" % var))
cfg.update(name="final_%s_e120" % var, epochs=120, patience=30)
try:
    s = json.load(open("work/runs/tune_summary.json"))
    ref, best = s["reference"]["val_mask_mAP50_95"], s["best"]
    if s.get("variant") == var and best["val_mask_mAP50_95"] > ref + 0.01:
        cfg.update({k: round(v, 6) for k, v in best["params"].items()})
        cfg["optimizer"] = "SGD"
        note = "hyperparamètres de l'essai %d (val %.4f > référence %.4f + 0.01)" % (best["trial"], best["val_mask_mAP50_95"], ref)
    else:
        note = "réglages par défaut (meilleur essai %d val %.4f, référence %.4f, tuning sur '%s' : gain <= 0.01 ou autre variante)" % (
            best["trial"], best["val_mask_mAP50_95"], ref, s.get("variant"))
except Exception as e:
    note = "réglages par défaut (pas de résultat de tuning : %s)" % e
with open("work/configs/final_%s_e120.yaml" % var, "w") as f:
    f.write("# Run final : variante %s (meilleure moyenne VAL), 120 epochs, patience 30\n# Hyperparamètres : %s\n" % (var, note))
    yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
print("%s décision run final : %s" % (datetime.datetime.now().strftime("%a %d %b %H:%M:%S"), note))
PYEOF
lancer final_${VAR}_e120

# 4) Deuxième graine de sam2cp si gain au-delà du bruit et assez de temps (≈ 60 min) avant 05h30
S0=$(val_map sam2cp_s0)
SEUIL=$(python3 - <<'PYEOF'
import json, glob, statistics
v = [json.load(open(f))["eval"]["val"]["mask_mAP50_95"] for f in sorted(glob.glob("work/runs/baseline_s[0-9]/record.json"))]
print("%.4f" % (statistics.mean(v) + 2 * statistics.stdev(v)))
PYEOF
)
if python3 -c "import sys; sys.exit(0 if $S0 > $SEUIL else 1)"; then
  if [ $(minutes_avant 5 30) -ge 60 ]; then
    echo "$(date) sam2cp_s0 val=$S0 > seuil $SEUIL : on lance sam2cp_s1" >> $LOG
    lancer sam2cp_s1
  else
    echo "$(date) sam2cp_s0 val=$S0 > seuil $SEUIL mais pas assez de temps avant 05h30 pour sam2cp_s1" >> $LOG
  fi
else
  echo "$(date) sam2cp_s0 val=$S0 <= seuil $SEUIL : pas de 2e graine (point d'ablation)" >> $LOG
fi

# 5) yolo26n_s1 seulement s'il reste au moins 1h15 avant 06h00
if [ $(minutes_avant 6 0) -ge 75 ]; then
  lancer yolo26n_s1
else
  echo "$(date) pas assez de temps pour yolo26n_s1" >> $LOG
fi
echo "$(date) file de nuit : terminée" >> $LOG
