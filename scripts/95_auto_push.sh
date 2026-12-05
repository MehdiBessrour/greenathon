#!/bin/bash
# 95_auto_push.sh — pousse automatiquement sur GitHub (MehdiBessrour/greenathon, main) à chaque étape
# importante de la file de nuit, en lisant work/runs/queue.log :
#   fin du mini-tuning, fin de sam2cp_s0, fin du run final, fin de la file.
# Service séparé : l'entraînement ne dépend jamais de git. Si un push échoue, on l'écrit dans queue.log et on continue.
# Ne fait rien tant que « gh auth status » échoue (pas encore connecté à GitHub).
W=/home/raki/Desktop/grenathon1.0/work
LOG=$W/runs/queue.log
DONE=$W/runs/.auto_push_done          # étapes déjà poussées
touch $DONE
declare -A MSG=(
  ["mini-tuning code="]="Résultats du mini-tuning Optuna (13 essais, objectif val)"
  ["export COCO sam2cp_s0"]="P3 méthode 2 : SAM 2 copier-coller (sam2cp_s0) évalué"
  ["export COCO final_"]="Run final 120 epochs évalué (record.json, best.pt, COCO, tableau de bord)"
  ["file de nuit : terminée"]="File de nuit terminée : tous les résultats"
  ["mesures Pi du matin"]="Mesures Raspberry Pi 5 du modèle final"
)
while true; do
  if gh auth status > /dev/null 2>&1; then
    for key in "${!MSG[@]}"; do
      if grep -q "$key" $LOG 2>/dev/null && ! grep -qxF "$key" $DONE; then
        if timeout 600 bash $W/scripts/sync_repo.sh "${MSG[$key]}" >> $W/runs/auto_push.log 2>&1; then
          echo "$key" >> $DONE
          echo "$(date) push GitHub OK : ${MSG[$key]} ($(git -C /home/raki/Desktop/grenathon1.0/greenathon_repo rev-parse --short HEAD))" >> $LOG
        else
          echo "$(date) push GitHub ÉCHEC (on continue) : ${MSG[$key]}" >> $LOG
          echo "$key" >> $DONE          # pas de boucle d'échecs ; le prochain push enverra tout
        fi
      fi
    done
  fi
  sleep 120
done
