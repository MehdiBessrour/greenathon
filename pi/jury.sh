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

# 3) Mesure (20 s de repos pour la puissance de base, 20 images de chauffe hors stats, 300 images mesurées)
NAME=jury_$(date +%H%M%S)
$PY bench_pi.py --model $M --images images_test --threads 4 --n 300 --idle 20 --warmup 20 --fastmask 1 $CFGARG \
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
echo "Relancer la démo en direct :  setsid nohup $PY live/live_server.py --model $M > resultats/live_server.log 2>&1 &"
