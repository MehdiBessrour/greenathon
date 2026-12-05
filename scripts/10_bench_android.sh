#!/bin/bash
# 10_bench_android.sh — P5 : mesure sur le téléphone (Redmi 10 2022) du modèle NCNN 640x640.
#
# Mesure : latence de chaque inférence (p50, p95), FPS, puissance (courant x tension batterie,
# en retirant la consommation au repos), énergie par image (J/image), FPS/W,
# températures (batterie + zones thermiques) au cours du temps, RAM (pic VmHWM du processus).
#
# IMPORTANT : la mesure d'énergie n'a de sens que si le téléphone NE CHARGE PAS.
#   -> utiliser le débogage sans fil (Paramètres > Options développeur > Débogage sans fil),
#      puis débrancher le câble USB. Le script refuse de mesurer l'énergie si status=Charging.
#   Écran : luminosité minimale, mode avion conseillé (wifi gardé pour adb), batterie > 50 %.
#
# Usage :
#   bash work/scripts/10_bench_android.sh <dossier_modele_ncnn> <nom_mesure> [threads] [gpu 0|1] [loops] [warmup]
# Exemple :
#   bash work/scripts/10_bench_android.sh work/export/baseline_s0/ncnn_fp16 fp16_cpu4 4 0 200 20
#   bash work/scripts/10_bench_android.sh work/export/baseline_s0/ncnn_fp16 fp16_vulkan 4 1 200 20
# Sortie : work/reports/p5_android/<nom_mesure>_{latency,sensors}.csv + _summary.txt
set -e
cd "$(dirname "$0")/../.."
MODEL_DIR=$1; NAME=$2; THREADS=${3:-4}; GPU=${4:-0}; LOOPS=${5:-200}; WARMUP=${6:-20}
IDLE_S=30                                   # durée de la mesure au repos (secondes)
BENCH=work/android/build/bench_seg
OUT=work/reports/p5_android; mkdir -p $OUT
R=/data/local/tmp/grn                       # dossier de travail sur le téléphone

[ -f "$BENCH" ] || { echo "bench_seg absent : lancer work/android/build_bench.sh"; exit 1; }
[ "$(adb get-state 2>/dev/null)" = "device" ] || { echo "aucun téléphone : adb devices"; exit 1; }
echo "Téléphone : $(adb shell getprop ro.product.model) / Android $(adb shell getprop ro.build.version.release) / SoC $(adb shell getprop ro.soc.model)"

# 1) Copie du binaire et du modèle
adb shell mkdir -p $R
adb push -q $BENCH $R/bench_seg
adb push -q $MODEL_DIR/model.ncnn.param $R/model.ncnn.param
adb push -q $MODEL_DIR/model.ncnn.bin $R/model.ncnn.bin
adb shell chmod 755 $R/bench_seg

STATUS=$(adb shell cat /sys/class/power_supply/battery/status | tr -d '\r')
echo "Batterie : $STATUS, $(adb shell cat /sys/class/power_supply/battery/capacity | tr -d '\r') %"
[ "$STATUS" = "Charging" ] && echo "ATTENTION : le téléphone charge -> énergie NON valide (latence OK)."

# 2) Script d'échantillonnage côté téléphone (toutes les 0,25 s) : temps, courant, tension, températures
cat > /tmp/grn_sampler.sh <<'EOF'
B=/sys/class/power_supply/battery
Z=""
for z in /sys/class/thermal/thermal_zone*; do
  [ -r $z/temp ] && cat $z/temp >/dev/null 2>&1 && Z="$Z $z"
done
printf "t_s,current_now,voltage_now,batt_temp_dC"
for z in $Z; do printf ",%s" "$(cat $z/type)"; done; echo
while true; do
  read up _ < /proc/uptime
  printf "%s,%s,%s,%s" "$up" "$(cat $B/current_now)" "$(cat $B/voltage_now)" "$(cat $B/temp)"
  for z in $Z; do printf ",%s" "$(cat $z/temp)"; done; echo
  sleep 0.25
done
EOF
adb push -q /tmp/grn_sampler.sh $R/sampler.sh

# 3) Repos (IDLE_S s) puis benchmark, avec l'échantillonneur en parallèle
adb shell "sh $R/sampler.sh > $R/sensors.csv 2>/dev/null & echo \$! > $R/sampler.pid"
echo "Mesure au repos ${IDLE_S}s ..."; sleep $IDLE_S
T_START=$(adb shell "cut -d' ' -f1 /proc/uptime" | tr -d '\r')
echo "Benchmark : threads=$THREADS gpu=$GPU warmup=$WARMUP loops=$LOOPS ..."
adb shell "cd $R && ./bench_seg model.ncnn.param model.ncnn.bin $THREADS $GPU $WARMUP $LOOPS > latency.txt 2> bench_err.txt; cut -d' ' -f1 /proc/uptime > t_end.txt"
sleep 2
adb shell "kill \$(cat $R/sampler.pid)" || true
T_END=$(adb shell cat $R/t_end.txt | tr -d '\r')
adb pull -q $R/latency.txt $OUT/${NAME}_latency_raw.txt
adb pull -q $R/sensors.csv $OUT/${NAME}_sensors.csv
adb shell cat $R/bench_err.txt

# 4) Résumé (python3 sur le PC)
python3 - "$OUT" "$NAME" "$T_START" "$T_END" "$WARMUP" "$LOOPS" "$STATUS" <<'EOF'
import csv, statistics, sys
out, name, t0, t1, warm, loops, status = sys.argv[1:]
t0, t1 = float(t0), float(t1)
lat, hwm = [], None
for line in open(f"{out}/{name}_latency_raw.txt"):
    if line.startswith("# VmHWM_kB="): hwm = int(line.split("=")[1])
    elif line[0].isdigit(): lat.append(float(line.split(",")[1]))
with open(f"{out}/{name}_latency.csv", "w") as f:
    f.write("iter,ms\n" + "".join(f"{i},{v}\n" for i, v in enumerate(lat)))
lat_s = sorted(lat)
p = lambda q: lat_s[min(len(lat_s) - 1, int(q * (len(lat_s) - 1) + 0.5))]
mean = statistics.mean(lat)
rows = list(csv.DictReader(open(f"{out}/{name}_sensors.csv")))
def watts(r):
    i, v = abs(float(r["current_now"])), float(r["voltage_now"])
    i = i / 1e6 if i > 20000 else i / 1e3          # µA (cas normal) ou mA (certains Xiaomi)
    v = v / 1e6 if v > 100 else v                   # µV -> V
    return i * v
idle = [watts(r) for r in rows if float(r["t_s"]) < t0 - 1]
busy = [watts(r) for r in rows if t0 <= float(r["t_s"]) <= t1]
p_idle, p_busy = statistics.mean(idle), statistics.mean(busy)
p_net = p_busy - p_idle
temps = [k for k in rows[0] if k not in ("t_s", "current_now", "voltage_now")]
def tmax(k, sel):
    v = [float(r[k]) for r in sel if r[k] not in ("", None)]
    return max(v) / (10 if k == "batt_temp_dC" else 1000) if v else float("nan")
sel_busy = [r for r in rows if t0 <= float(r["t_s"]) <= t1]
txt = [f"=== {name} ===",
       f"inférences : {len(lat)} (après {warm} de chauffe) | statut batterie : {status}",
       f"latence ms : moyenne {mean:.1f} | p50 {p(.5):.1f} | p95 {p(.95):.1f} | min {lat_s[0]:.1f} | max {lat_s[-1]:.1f}",
       f"FPS (1000/moyenne) : {1000 / mean:.2f}",
       f"puissance : repos {p_idle:.2f} W | pendant le bench {p_busy:.2f} W | nette {p_net:.2f} W",
       f"énergie nette par image : {p_net * mean / 1000:.3f} J | FPS/W (net) : {(1000 / mean) / p_net if p_net > 0 else float('nan'):.2f}",
       f"RAM pic (VmHWM) : {hwm / 1024 if hwm else float('nan'):.1f} Mo",
       "températures max pendant le bench (°C) : " + ", ".join(f"{k}={tmax(k, sel_busy):.1f}" for k in temps[:8]),
       f"début/fin bench (uptime s) : {t0:.1f} / {t1:.1f} ; durée {t1 - t0:.1f} s"]
if status == "Charging":
    txt.append("ATTENTION : téléphone en charge pendant la mesure -> puissance/énergie NON valides.")
open(f"{out}/{name}_summary.txt", "w").write("\n".join(txt) + "\n")
print("\n".join(txt))
EOF
