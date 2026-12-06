#!/bin/bash
# 97c_queue_prune.sh — tour 3 : réentraînements courts des modèles élagués, APRÈS les graines sam2cp_s1/s2
# (on n'interrompt pas les graines ; yolo26n_s1 est abandonné au profit du tour 3).  Usage : 97c_queue_prune.sh p20 p30
cd /home/raki/Desktop/grenathon1.0
PY=work/.venv_cu124/bin/python
LOG=work/runs/queue.log
until grep -q "export COCO sam2cp_s2" $LOG; do sleep 30; done
if systemctl --user is-active --quiet grn-queue-seeds; then
  systemctl --user stop grn-queue-seeds; rm -rf work/runs/yolo26n_s1
  echo "$(date) yolo26n_s1 abandonné : GPU réservé au tour 3 (élagage)" >> $LOG
fi
for p in "$@"; do
  echo "$(date) tour 3 : réentraînement $p (30 epochs)" >> $LOG
  $PY work/scripts/22_prune_finetune.py $p --epochs 30 > work/runs_prune/$p/ft.log 2>&1
  echo "$(date) tour 3 : réentraînement $p code=$? $(grep -o '"val_mask_mAP50_95": [0-9.]*' work/runs_prune/$p/record.json)" >> $LOG
done
echo "$(date) tour 3 : file terminée" >> $LOG
