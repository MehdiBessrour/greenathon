#!/bin/bash
# 96_watch_dashboard.sh — reconstruit le tableau de bord dès qu'un record.json (fin de run / évaluation)
# ou une mesure Pi est plus récent que tuner.html. Service séparé : on ne modifie pas les files GPU en cours.
cd /home/raki/Desktop/grenathon1.0
H=work/dashboard/tuner.html
while true; do
  if [ -n "$(find work/runs/*/record.json work/reports/pi_results work/reports/p5_quant.csv work/dashboard/tuner_template.html -newer $H 2>/dev/null | head -1)" ]; then
    python3 work/scripts/12_build_dashboard.py >> work/runs/dashboard_build.log 2>&1
  fi
  sleep 60
done
