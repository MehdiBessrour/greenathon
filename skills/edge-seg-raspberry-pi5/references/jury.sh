#!/bin/bash
# jury.sh — mesure officielle devant le jury, en UNE commande, sur la Raspberry Pi 5 :
#   bash ~/grn/jury.sh                 (modèle final : model_final/ s'il existe, sinon model_ncnn_yolo26/)
#   bash ~/grn/jury.sh model_ncnn      (autre modèle NCNN)
# Étapes : vérifications (Chromium fermé, pas de bridage, température) -> arrêt de la démo en direct
# -> chauffe -> 300 images de test à 640x640, 4 threads, masques complets -> tableau + points du barème.
cd "$(dirname "$0")"
PY=${PY:-$HOME/grn/venv/bin/python}
CFG=pi_tuner_best.yaml                       # réglages d'exécution figés par le tuner Pi (16_pi_tuner.py)
CFG_MODEL=$( [ -f $CFG ] && grep "^model_dir:" $CFG | cut -d: -f2 | tr -d " " )
M=${1:-$( [ -d model_final ] && echo model_final || echo ${CFG_MODEL:-model_ncnn_yolo26} )}
CFGARG=$( [ -f $CFG ] && echo "--config $CFG" )
# options d'environnement du tuner : cœurs utilisés (affinity) et attente OpenMP (omp_wait)
AFF=$( [ -f $CFG ] && grep "^affinity:" $CFG | cut -d: -f2 | tr -d " " )
OMPW=$( [ -f $CFG ] && grep "^omp_wait:" $CFG | cut -d: -f2 | tr -d " " )
PRE=""
[ "$AFF" = "c123" ] && PRE="taskset -c 1-3"
[ -n "$OMPW" ] && [ "$OMPW" != "defaut" ] && export OMP_WAIT_POLICY=$(echo $OMPW | tr a-z A-Z)
export GRN_AFFINITY=${AFF:-tous}
[ -f $CFG ] && echo "Réglages figés : $CFG ($(grep -v '^#' $CFG | tr '\n' ' '))"
echo "=== Mesure officielle — $(cat /proc/device-tree/model | tr -d '\0') — modèle $M ==="

# 1) Vérifications
n=$(pgrep -c chromium || true)
if [ "${n:-0}" != "0" ]; then echo "ATTENTION : Chromium est ouvert ($n processus) -> fermez-le pour une mesure juste."; fi
th=$(vcgencmd get_throttled | cut -d= -f2)
echo "Bridage (throttled) : $th  $( [ "$th" = "0x0" ] && echo '(OK)' || echo '(ATTENTION : bridage déjà arrivé depuis le démarrage)')"
echo "Température : $(vcgencmd measure_temp | cut -d= -f2) | fréquence CPU : $(( $(vcgencmd measure_clock arm | cut -d= -f2) / 1000000 )) MHz"
fan=$(cat /sys/devices/platform/cooling_fan/hwmon/*/fan1_input 2>/dev/null)
echo "Ventilateur : ${fan:-non détecté} tr/min"

# 2) La démo en direct utilise le CPU : on l'arrête pendant la mesure
P=$(pgrep -f "[l]ive/live_server.py")
[ -n "$P" ] && { echo "Arrêt de la démo en direct (pid $P) pendant la mesure"; kill -TERM $P; sleep 2; }

# 2 bis) Contrôle avant vol : aucun autre calcul en cours, CPU au repos, Pi pas trop chaude
autres=$(pgrep -af "python" | grep -v -E "jury|pgrep" | grep -E "bench_pi|live_server|thr_test|tuner|ncnn" )
if [ -n "$autres" ]; then
  echo "ATTENTION : d'autres calculs tournent encore (ils fausseraient la mesure) :"; echo "$autres" | sed 's/^/   /'
  echo "-> redémarrez la Pi ou arrêtez ces programmes (kill <pid>), puis relancez jury.sh"; exit 1
fi
# CPU au repos : utilisation réelle mesurée sur 3 s (la « load average » réagit trop lentement juste après un autre calcul)
occ=$(python3 - <<'PYEOF'
import time
def snap():
    v = [int(x) for x in open("/proc/stat").readline().split()[1:]]
    return sum(v), v[3] + v[4]
t1, i1 = snap(); time.sleep(3); t2, i2 = snap()
print(round(100 * (1 - (i2 - i1) / max(1, t2 - t1)), 1))
PYEOF
)
if python3 -c "import sys; sys.exit(0 if $occ < 15 else 1)"; then
  echo "CPU au repos : $occ % utilisé (OK)"
else
  echo "ATTENTION : CPU déjà utilisé à $occ % au repos (devrait être < 15 %). Programmes les plus gourmands :"
  ps -eo pcpu,pid,etime,args --sort=-pcpu | head -6 | cut -c1-110 | sed 's/^/   /'
  echo "-> redémarrez la Pi ou fermez ces programmes pour une mesure juste."
fi
for i in $(seq 1 12); do                     # jusqu'à 60 s pour redescendre sous 65 °C (ventilateur actif)
  t=$(vcgencmd measure_temp | grep -o "[0-9.]*" | head -1)
  python3 -c "import sys; sys.exit(0 if $t < 65 else 1)" && break
  echo "Température $t °C >= 65 °C : attente 5 s (refroidissement)"; sleep 5
done
echo "Température au départ : $(vcgencmd measure_temp | cut -d= -f2)"

# 3) Mesure (20 s de repos pour la puissance de base, 20 images de chauffe hors stats, 300 images mesurées)
NAME=jury_$(date +%H%M%S)
$PRE $PY bench_pi.py --model $M --images images_test --threads 4 --n 300 --idle 20 --warmup 20 --fastmask 1 $CFGARG \
  --name $NAME > /dev/null 2>&1 || { echo "Erreur de mesure"; exit 1; }

# 4) Tableau
$PY - "resultats/$NAME/summary.json" <<'EOF'
import json, sys
s = json.load(open(sys.argv[1]))
e, p = s["latence_bout_en_bout_ms"], s["puissance_W"]
fps, p95 = s["fps_bout_en_bout"], e["p95"]
pf = 6 if fps >= 10 else 4 if fps >= 5 else 2 if fps >= 2 else 0
pl = 4 if p95 < 150 else 2 if p95 <= 500 else 1
rows = [("Modèle", "%s (%s, %.2f Mo)" % (s["modele"], s["backend"].upper(), s["taille_modele_Mo"])),
        ("Entrée / threads", "640 x 640 / %d threads" % s["threads"]),
        ("Images mesurées", "%d (chauffe %d images, %.1f s, hors stats)" % (s["inferences"], s["chauffe"]["inferences"], s["chauffe"]["duree_ms"] / 1000)),
        ("FPS (bout en bout)", "%.2f   -> %d / 6 pts" % (fps, pf)),
        ("Latence p50", "%.1f ms" % e["p50"]),
        ("Latence p95", "%.1f ms   -> %d / 4 pts" % (p95, pl)),
        ("Réseau seul p50", "%.1f ms" % s["latence_reseau_ms"]["p50"]),
        ("Puissance nette", "%.2f W (repos %.2f W, pendant %.2f W ; PMIC)" % (p["nette"], p["repos"], p["bench"])),
        ("Énergie par image", "%.3f J" % s["energie_J_par_image_nette"]),
        ("FPS / W (net)", "%s" % s["fps_par_watt_net"]),
        ("Température max", "%.1f °C" % s["temperature_max_c"]),
        ("Bridage pendant la mesure", ", ".join(s["throttled_vus"])),
        ("RAM du processus", "%.0f Mo" % s["ram_rss_Mo"])]
w = max(len(a) for a, _ in rows)
print("\n" + "-" * 64)
for a, b in rows:
    print("%-*s : %s" % (w, a, b))
print("-" * 64)
print("Score embarqué (FPS + latence) : %d / 10" % (pf + pl))
print("Détails : %s" % sys.argv[1])
EOF
echo
echo "Relancer la démo en direct :  setsid nohup $PRE $PY live/live_server.py --model $M > resultats/live_server.log 2>&1 &"
