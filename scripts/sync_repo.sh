#!/bin/bash
# sync_repo.sh — copie le tableau de bord, les scripts, les rapports, les record.json et le kit Pi
# vers le dépôt GitHub (greenathon_repo), puis commit + push. Une seule commande :
#   bash /home/raki/Desktop/grenathon1.0/work/scripts/sync_repo.sh "message du commit"
# Respect du travail des coéquipiers :
#   1) on récupère d'abord leurs commits (git pull --rebase) ;
#   2) tout fichier modifié par quelqu'un d'autre depuis NOTRE dernier push n'est PAS écrasé
#      (on garde leur version et on affiche un avertissement), sauf nos sorties générées
#      (runs/**, reports/**) ; dashboard/tuner.html modifié par eux n'est jamais écrasé.
# Rien de secret n'est copié (pas de clé SSH, pas de .venv, pas de données du dataset). Jamais de push forcé.
set -e
W=/home/raki/Desktop/grenathon1.0/work
R=/home/raki/Desktop/grenathon1.0/greenathon_repo
MSG=${1:-"Mise à jour du tableau de bord et des résultats"}
LAST_FILE=$R/.git/chameleons_last_push
cd $R

# 1) Récupérer le travail des coéquipiers (arbre propre requis)
if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "ARRÊT : le dépôt local a des modifications non commitées :"; git status --short; exit 1
fi
git pull --rebase -q origin main || { echo "ARRÊT : conflit pendant git pull --rebase"; git rebase --abort 2>/dev/null; exit 1; }

# 2) Fichiers modifiés par d'autres depuis notre dernier push -> protégés (sauf sorties générées)
LAST=$(cat $LAST_FILE 2>/dev/null || echo "")
PROTECT=$(mktemp)
if [ -n "$LAST" ] && git cat-file -e "$LAST" 2>/dev/null; then
  git log --format= --name-only "$LAST"..HEAD | sort -u | grep -v -E "^(runs/|reports/)" | grep -v "^$" > $PROTECT || true
fi
if [ -s $PROTECT ]; then
  echo "AVERTISSEMENT : fichiers modifiés par un coéquipier, on garde LEUR version (non écrasés) :"
  sed 's/^/   /' $PROTECT
fi
# règle rsync : chemin relatif au dossier copié, ex. dashboard/tuner.html -> /tuner.html pour la copie de dashboard/
excl () { grep "^$1/" $PROTECT | sed "s#^$1/#/#" ; }

python3 $W/scripts/12_build_dashboard.py > /dev/null 2>&1 || true
mkdir -p dashboard scripts configs reports runs pi
rsync -a --delete --exclude-from=<(excl dashboard) $W/dashboard/ dashboard/
rsync -a --delete --exclude "__pycache__" --exclude-from=<(excl scripts) $W/scripts/ scripts/
rsync -a --delete --exclude "tune/" --exclude-from=<(excl configs) $W/configs/ configs/
rsync -a --delete --exclude "*.pkl" $W/reports/ reports/
# record.json + args.yaml + résultats d'éval de chaque run (pas les gros fichiers)
rsync -a --delete --prune-empty-dirs --exclude "smoke/" --exclude "tune_t*/" --include "*/" --include "record.json" --include "args.yaml" \
  --include "results.csv" --include "eval_*.csv" --include "chameleons_predictions.json" --exclude "*" $W/runs/ runs/
cp $W/runs/queue.log runs/ 2>/dev/null || true
mkdir -p runs_pi_tuner && cp $W/runs_pi_tuner/pi_tuner_summary.json $W/runs_pi_tuner/pi_tuner.log runs_pi_tuner/ 2>/dev/null || true
cp $W/runs/tune_summary.json runs/ 2>/dev/null || true
# poids légers (< 50 Mo) des modèles principaux
for r in baseline_s0 yolo26n_s0; do
  [ -f $W/runs/$r/weights/best.pt ] && mkdir -p runs/$r/weights && cp $W/runs/$r/weights/best.pt runs/$r/weights/
done
for f in $W/runs/final_*/weights/best.pt; do
  [ -f "$f" ] && d=runs/$(basename $(dirname $(dirname $f)))/weights && mkdir -p $d && cp $f $d/
done
# agent scientifique n8n (P6) : SANS la base n8n (contient sa clé de chiffrement), sans prédictions brutes
mkdir -p automation
rsync -a --delete --exclude "n8n_data" --exclude "*.pkl" --exclude "gt_*.json" --exclude "__pycache__" \
  --exclude "podman_pull.log" --exclude "raw" --exclude-from=<(excl automation) $W/automation/ automation/
mkdir -p runs_pi_tuner_r2 && cp $W/runs_pi_tuner_r2/pi_tuner_r2_summary.json $W/runs_pi_tuner_r2/pi_tuner_r2.log runs_pi_tuner_r2/ 2>/dev/null || true
# kit Raspberry Pi, SANS les images du dataset
rsync -a --delete --exclude "images_test" --exclude "images_val*" --exclude "resultats" --exclude "__pycache__" --exclude-from=<(excl pi) $W/pi_a_copier/ pi/
rm -f $PROTECT

# 3) Contrôles de sécurité avant commit : aucune clé ni secret, aucun fichier > 50 Mo
git add -A
if git diff --cached --name-only | grep -v "sync_repo.sh$" | tr '\n' '\0' | xargs -0 -r grep -l -I -E "PRIVATE KEY|ghp_[A-Za-z0-9]{20}|github_pat_" 2>/dev/null; then
  echo "ARRÊT : un fichier contient ce qui ressemble à un secret (voir ci-dessus)."; git reset -q; exit 1
fi
big=$(git diff --cached --name-only -z | xargs -0 -r du -k 2>/dev/null | awk '$1 > 51200 {print $2}')
[ -n "$big" ] && { echo "ARRÊT : fichier > 50 Mo : $big"; git reset -q; exit 1; }
if git diff --cached --quiet; then echo "Rien de nouveau à pousser."; git rev-parse HEAD > $LAST_FILE; exit 0; fi
git commit -q -m "$MSG

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01SEaKDwUs6BVVSvFbP75NKN"

# 4) Push (jamais forcé) ; si le distant a bougé entre-temps, on rebase et on réessaie
for i in 1 2 3 4; do
  if git push -u origin main; then git rev-parse HEAD > $LAST_FILE; break; fi
  echo "échec du push, nouvel essai dans $((2**i)) s"; sleep $((2**i))
  git pull --rebase -q origin main || { git rebase --abort 2>/dev/null; echo "ARRÊT : conflit"; exit 1; }
done
git log --oneline -1
