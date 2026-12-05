#!/bin/bash
# run_all.sh — toutes les mesures P5 sur la Pi 5 (à lancer SUR la Pi, après setup_pi.sh).
#  1) 300 inférences avec 2, 3 puis 4 threads ;
#  2) 5 minutes en continu avec 4 threads (montre la chauffe / le bridage).
# Durée totale : environ 20 minutes. Résultats dans resultats/<nom>/summary.json
set -e
cd "$(dirname "$0")"
PY=${PY:-$HOME/grn/venv/bin/python}
for t in 2 3 4; do
  $PY bench_pi.py --model model_ncnn --images images_test --threads $t --n 300 --name ncnn_fp16_t${t}_n300
done
# ONNX Runtime INT8 (calibré sur 200 images du train) : comparaison de vitesse avec NCNN FP16
[ -f model_onnx_int8.onnx ] && $PY bench_pi.py --model model_onnx_int8.onnx --images images_test --threads 4 --n 300 --idle 15 --name onnx_int8_t4_n300
$PY bench_pi.py --model model_ncnn --images images_test --threads 4 --duration 300 --name ncnn_fp16_t4_soutenu300s
$PY - <<'PYEOF'
import json, glob
print("\n%-16s %6s %8s %8s %7s %7s %8s %6s %s" % ("mesure", "FPS", "p50 ms", "p95 ms", "W net", "J/img", "FPS/W", "T max", "throttled"))
for f in sorted(glob.glob("resultats/*/summary.json")):
    s = json.load(open(f)); e = s["latence_bout_en_bout_ms"]; p = s["puissance_W"]
    print("%-16s %6.2f %8.1f %8.1f %7.2f %7s %8s %6s %s" % (s["nom"], s["fps_bout_en_bout"], e["p50"], e["p95"],
          p["nette"], s["energie_J_par_image_nette"], s["fps_par_watt_net"], s["temperature_max_c"], s["throttled_vus"]))
PYEOF
