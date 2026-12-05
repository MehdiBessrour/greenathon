#!/bin/bash
# 99_queue_gpu.sh — File d'attente lancée en service système (ne dépend pas de la session Claude).
# 1) attend la fin de baseline_s0 ; 2) évalue baseline_s0 sur val et test + export COCO ;
# 3) raffine le train avec SAM 2 (GPU) ; 4) entraîne baseline_s1, baseline_s2, sam2_s0
#    l'un après l'autre, chacun évalué sur val et test à la fin.
cd /home/raki/Desktop/grenathon1.0
PY=work/.venv_cu124/bin/python
LOG=work/runs/queue.log
echo "$(date) début file d'attente" >> $LOG
while systemctl --user is-active --quiet grn-baseline-s0; do sleep 30; done
echo "$(date) baseline_s0 terminé" >> $LOG

evaluer () {   # $1 = nom du run
  for sp in val test; do
    $PY work/scripts/06_eval.py work/runs/$1/weights/best.pt $sp > work/runs/$1/eval_$sp.log 2>&1
    echo "$(date) eval $1 $sp code=$?" >> $LOG
  done
  $PY work/scripts/07_export_coco.py work/runs/$1/weights/best.pt test > work/runs/$1/export_coco.log 2>&1
  echo "$(date) export COCO $1 code=$?" >> $LOG
}

evaluer baseline_s0
$PY work/scripts/08_sam2_refine.py --device 0 > work/reports/p3_sam2_run.log 2>&1
echo "$(date) SAM2 raffinement code=$?" >> $LOG

for run in baseline_s1 baseline_s2 sam2_s0; do
  mkdir -p work/runs/$run
  $PY work/scripts/05_train.py work/configs/$run.yaml > work/runs/$run/train.log 2>&1
  echo "$(date) entraînement $run code=$?" >> $LOG
  evaluer $run
done
echo "$(date) file d'attente terminée" >> $LOG
