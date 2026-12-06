#!/bin/bash
# demarrer.sh — UNE commande pour tout démarrer :
#   bash ~/Desktop/grenathon1.0/demarrer.sh          modèle p20 sur la Pi + Lab API + n8n + tableau de bord et démo (sans mesure)
#   bash ~/Desktop/grenathon1.0/demarrer.sh --jury   MESURE OFFICIELLE du jury sur la Pi (jury.sh : la démo s'arrête pendant
#                                                    la mesure), tableau des points affiché ici, puis la démo reprend
#   bash ~/Desktop/grenathon1.0/demarrer.sh --stop   tout arrêter
# Conseil avant --jury : redémarrer la Pi, ne rien ouvrir dessus.
D="$(dirname "$(realpath "$0")")"
case "$1" in
  --jury) exec bash "$D/lancer_tout.sh" --jury ;;
  --stop) exec bash "$D/lancer_tout.sh" --stop ;;
  --etat) exec bash "$D/lancer_tout.sh" --etat ;;
  *)      exec bash "$D/lancer_tout.sh" --sans-mesure ;;
esac
