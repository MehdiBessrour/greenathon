#!/bin/bash
# sync_repo.sh — copie le tableau de bord, les scripts, les rapports, les record.json et le kit Pi
# vers le dépôt GitHub (greenathon_repo), puis commit + push. Une seule commande :
#   bash /home/raki/Desktop/grenathon1.0/work/scripts/sync_repo.sh "message du commit"
# Rien de secret n'est copié (pas de clé SSH, pas de .venv, pas de données du dataset).
set -e
W=/home/raki/Desktop/grenathon1.0/work
R=/home/raki/Desktop/grenathon1.0/greenathon_repo
MSG=${1:-"Mise à jour du tableau de bord et des résultats"}
cd $R

python3 $W/scripts/12_build_dashboard.py > /dev/null 2>&1 || true
mkdir -p dashboard scripts configs reports runs pi
rsync -a --delete $W/dashboard/ dashboard/
rsync -a --delete --exclude "__pycache__" $W/scripts/ scripts/
rsync -a --delete --exclude "tune/" $W/configs/ configs/
rsync -a --delete --exclude "*.pkl" $W/reports/ reports/
# record.json + args.yaml + résultats d'éval de chaque run (pas les gros fichiers)
rsync -a --delete --prune-empty-dirs --exclude "smoke/" --exclude "tune_t*/" --include "*/" --include "record.json" --include "args.yaml" \
  --include "results.csv" --include "eval_*.csv" --include "chameleons_predictions.json" --exclude "*" $W/runs/ runs/
cp $W/runs/queue.log runs/ 2>/dev/null || true
cp $W/runs/tune_summary.json runs/ 2>/dev/null || true
# poids légers (< 50 Mo) des modèles principaux
for r in baseline_s0 yolo26n_s0; do
  [ -f $W/runs/$r/weights/best.pt ] && mkdir -p runs/$r/weights && cp $W/runs/$r/weights/best.pt runs/$r/weights/
done
for f in $W/runs/final_*/weights/best.pt; do
  [ -f "$f" ] && d=runs/$(basename $(dirname $(dirname $f)))/weights && mkdir -p $d && cp $f $d/
done
# kit Raspberry Pi, SANS les images du dataset
rsync -a --delete --exclude "images_test" --exclude "resultats" --exclude "__pycache__" $W/pi_a_copier/ pi/

# Contrôle de sécurité avant commit : aucune clé ni secret
git add -A
if git diff --cached --name-only | grep -v "sync_repo.sh$" | tr '\n' '\0' | xargs -0 -r grep -l -I -E "PRIVATE KEY|ghp_[A-Za-z0-9]{20}|github_pat_" 2>/dev/null; then
  echo "ARRÊT : un fichier contient ce qui ressemble à un secret (voir ci-dessus)."; exit 1
fi
big=$(git diff --cached --name-only -z | xargs -0 -r du -k 2>/dev/null | awk '$1 > 51200 {print $2}')
[ -n "$big" ] && { echo "ARRÊT : fichier > 50 Mo : $big"; exit 1; }
git diff --cached --quiet && { echo "Rien de nouveau à pousser."; exit 0; }
git commit -q -m "$MSG

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01SEaKDwUs6BVVSvFbP75NKN"
B=$(git rev-parse --abbrev-ref HEAD)
for i in 1 2 3 4; do
  git push -u origin $B && break
  echo "échec du push, nouvel essai dans $((2**i)) s"; sleep $((2**i))
done
git log --oneline -1
