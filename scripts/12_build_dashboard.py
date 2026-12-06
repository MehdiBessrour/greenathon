# -*- coding: utf-8 -*-
"""
12_build_dashboard.py — construit work/dashboard/tuner.html (fichier unique, hors ligne)
en y intégrant toutes les données actuelles :
  - work/runs/*/record.json (+ args.yaml = hyperparamètres réels d'Ultralytics)
  - work/reports/pi_results/*/summary.json (mesures Raspberry Pi 5 rapatriées)
  - work/reports/p5_quant.csv (précision de chaque format d'export)
Usage :  python3 work/scripts/12_build_dashboard.py
(appelé automatiquement à la fin de chaque run de la file GPU)
"""
import csv
import datetime
import glob
import json
import os

import yaml

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TPL = os.path.join(WORK, "dashboard", "tuner_template.html")
OUT = os.path.join(WORK, "dashboard", "tuner.html")

runs = []
for f in sorted(glob.glob(os.path.join(WORK, "runs", "*", "record.json"))):
    name = os.path.basename(os.path.dirname(f))
    if name == "smoke":
        continue
    try:
        r = json.load(open(f))
    except Exception:
        continue
    r.setdefault("name", name)
    a = os.path.join(os.path.dirname(f), "args.yaml")
    if os.path.exists(a):
        try:
            r["args"] = yaml.safe_load(open(a))
        except Exception:
            pass
    # On allège : les métriques par epoch utiles au tableau seulement
    r["epochs"] = [{k: e[k] for k in ("epoch", "time", "metrics/mAP50-95(M)", "metrics/mAP50(M)") if k in e}
                   for e in r.get("epochs", [])]
    r.pop("best", None)
    runs.append(r)

pi = []
for f in sorted(glob.glob(os.path.join(WORK, "reports", "pi_results", "*", "summary.json"))):
    try:
        pi.append(json.load(open(f)))
    except Exception:
        pass

quant = []
q = os.path.join(WORK, "reports", "p5_quant.csv")
if os.path.exists(q):
    for row in csv.DictReader(open(q)):
        row.setdefault("run", "baseline_s0")
        quant.append(row)

tune = None
tp = os.path.join(WORK, "runs", "tune_summary.json")
if os.path.exists(tp):
    try:
        tune = json.load(open(tp))
    except Exception:
        pass

pitune = None
pp = os.path.join(WORK, "runs_pi_tuner", "pi_tuner_summary.json")
if os.path.exists(pp):
    try:
        pitune = json.load(open(pp))
    except Exception:
        pass

pitune2 = None
pp2 = os.path.join(WORK, "runs_pi_tuner_r2", "pi_tuner_r2_summary.json")
if os.path.exists(pp2):
    try:
        pitune2 = json.load(open(pp2))
    except Exception:
        pass

# Tour 3 (irace + élagage) : uniquement des valeurs mesurées (runs_prune/, runs_pi_tuner_r3/)
tour3 = None
try:
    PR = os.path.join(WORK, "runs_prune")
    v4 = json.load(open(os.path.join(PR, "pi_vitesse_sans_ft", "summary.json")))["resultats"]
    v8 = json.load(open(os.path.join(PR, "pi_vitesse_r8_sans_ft", "summary.json")))["resultats"]
    c2 = json.load(open(os.path.join(PR, "pi_course2", "summary.json")))["resultats"]
    pt = json.load(open(os.path.join(PR, "p20", "precision_pt_val_test.json")))
    nc = json.load(open(os.path.join(PR, "p20", "precision_ncnn_val.json")))
    cout = [{"nom": "Final (0 %)", "gflops": 10.36, "params": "2,86 M", "reseau4": v4["model_final"]["reseau_p50"],
             "reseau8": v8["model_final"]["reseau_p50"], "j8": v8["model_final"]["j_img"]}]
    for r in (20, 30, 40):
        st = json.load(open(os.path.join(PR, "p%d" % r, "stats.json")))
        cout.append({"nom": "Élagué %d %%" % r, "gflops": st["GFLOPs_apres"], "params": "−%.1f %%" % st["reduction_params_pct"],
                     "reseau4": (v4.get("model_p%d_noft" % r) or {}).get("reseau_p50"),
                     "reseau8": v8["model_p%dr8_noft" % r]["reseau_p50"], "j8": v8["model_p%dr8_noft" % r]["j_img"]})
    tour3 = {"cout": cout,
             "course": [dict(nom="Final complet (référence, sauvegarde model_full)", **{k: c2["model_final"][k] for k in ("fps", "p95", "j_img", "w_net", "temp_max")}),
                        dict(nom="Élagué 20 %, réentraîné 60 epochs (embarqué + soumission officiels)", **{k: c2["model_p20"][k] for k in ("fps", "p95", "j_img", "w_net", "temp_max")})],
             "precision": [{"nom": "Validation, PyTorch (critère écrit : ≥ 0,540)", "final": pt["final_val"], "p20": pt["p20_ft60_val"]},
                           {"nom": "Validation, NCNN FP16 (format déployé)", "final": nc["final"], "p20": nc["p20"]},
                           {"nom": "Test, PyTorch (rapport seulement)", "final": pt["final_test"], "p20": pt["p20_ft60_test"]}],
             "irace": "aucun gain : réglage actuel 10,54-10,55 FPS / p95 104-105 ms, élite du tour 2 10,54-10,57 FPS / p95 102-107 ms "
                      "(300 images val, 2 passages) ; pi_tuner_best.yaml inchangé.",
             "decision": "Décision du 06/12 06:36 (Akrem) : le modèle ÉLAGUÉ p20 devient le modèle EMBARQUÉ officiel (~/grn/model_final ; "
                         "jury.sh 11,06 FPS, p95 101,6 ms, 77,4 °C, 10/10). Le modèle complet reste dans ~/grn/model_full (retour en une commande, "
                         "voir LISEZMOI). Soumission P4 (06:42) : prédictions de p20, le même modèle que sur la carte (COCO AP test 0,4991 ; modèle complet 0,5084 en référence). Perte déclarée : val NCNN 0,5515 → 0,5370 "
                         "(−0,0145), test 0,5244 → 0,5059 (−0,0185)."}
except Exception as e:
    print("tour 3 non inclus :", e)

data = {"tour3": tour3, "runs": runs, "pi": pi, "quant": quant, "tune": tune, "pitune": pitune, "pitune2": pitune2,
        "generated": datetime.datetime.now().strftime("%d/%m/%Y %H:%M")}
html = open(TPL, encoding="utf-8").read()
start, end = html.index("/*__DATA__*/"), html.index("/*__END__*/")
payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
html = html[:start] + "/*__DATA__*/" + payload + html[end:]
with open(OUT, "w", encoding="utf-8") as f:
    f.write(html)
print("Tableau de bord : %s (%d runs, %d mesures Pi, %.0f Ko)" % (OUT, len(runs), len(pi), os.path.getsize(OUT) / 1024))
