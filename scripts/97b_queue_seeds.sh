#!/bin/bash
# 97b_queue_seeds.sh — suite de la nuit : dès que le run final est évalué, on arrête la file v6
# (qui aurait lancé yolo26n_s1) et on lance d'abord les graines 1 et 2 de sam2cp (60 epochs, réglages par
# défaut, sans condition : il faut 3 graines pour l'ablation P3), puis yolo26n_s1 s'il reste le temps.
cd /home/raki/Desktop/grenathon1.0
PY=work/.venv_cu124/bin/python
LOG=work/runs/queue.log
until grep -q "export COCO final_" $LOG; do sleep 20; done
systemctl --user stop grn-queue-night6
rm -rf work/runs/yolo26n_s1                      # au cas où la file v6 l'aurait juste démarré
echo "$(date) file v6 arrêtée après le run final ; suite : sam2cp_s1, sam2cp_s2 (sans condition), puis yolo26n_s1 si le temps" >> $LOG

lancer () {
  mkdir -p work/runs/$1
  $PY work/scripts/05_train.py work/configs/$1.yaml > work/runs/$1/train.log 2>&1
  rc=$?; echo "$(date) entraînement $1 code=$rc" >> $LOG
  for sp in val test; do
    $PY work/scripts/06_eval.py work/runs/$1/weights/best.pt $sp > work/runs/$1/eval_$sp.log 2>&1
    rc=$?; echo "$(date) eval $1 $sp code=$rc" >> $LOG
  done
  $PY work/scripts/07_export_coco.py work/runs/$1/weights/best.pt test > work/runs/$1/export_coco.log 2>&1
  rc=$?; echo "$(date) export COCO $1 code=$rc" >> $LOG
  python3 work/scripts/11_compare_runs.py > /dev/null 2>&1
}
minutes_avant () {
  python3 -c "import datetime as d
n=d.datetime.now(); t=n.replace(hour=$1, minute=$2, second=0, microsecond=0)
t = t + d.timedelta(days=1) if t < n and n.hour >= 12 else t
print(int((t-n).total_seconds()//60))"
}
lancer sam2cp_s1
lancer sam2cp_s2
if [ $(minutes_avant 6 0) -ge 75 ]; then
  lancer yolo26n_s1
else
  echo "$(date) pas assez de temps pour yolo26n_s1" >> $LOG
fi
echo "$(date) file de nuit : terminée" >> $LOG
