#!/bin/bash
# 98_queue_yolo26.sh — attend la fin de la file GPU (grn-queue), puis entraîne YOLO26n-seg (yolo26n_s0)
# et l'évalue (06_eval val + test, 07_export_coco). Lancé en service système.
cd /home/raki/Desktop/grenathon1.0
PY=work/.venv_cu124/bin/python
LOG=work/runs/queue.log
while systemctl --user is-active --quiet grn-queue; do sleep 30; done
mkdir -p work/runs/yolo26n_s0
$PY work/scripts/05_train.py work/configs/yolo26n_s0.yaml > work/runs/yolo26n_s0/train.log 2>&1
rc=$?; echo "$(date) entraînement yolo26n_s0 code=$rc" >> $LOG
for sp in val test; do
  $PY work/scripts/06_eval.py work/runs/yolo26n_s0/weights/best.pt $sp > work/runs/yolo26n_s0/eval_$sp.log 2>&1
  rc=$?; echo "$(date) eval yolo26n_s0 $sp code=$rc" >> $LOG
done
$PY work/scripts/07_export_coco.py work/runs/yolo26n_s0/weights/best.pt test > work/runs/yolo26n_s0/export_coco.log 2>&1
rc=$?; echo "$(date) export COCO yolo26n_s0 code=$rc" >> $LOG
