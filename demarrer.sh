#!/bin/bash
# demarrer.sh — UNE commande pour tout démarrer (sans mesure officielle) :
#   modèle p20 sur la Raspberry Pi + Lab API + n8n sur le PC + tableau de bord, démo et Live Monitor dans le navigateur.
# Lancer :  bash ~/Desktop/grenathon1.0/demarrer.sh      (ou double-clic sur l'icône « GREENATHON — démarrer » du bureau)
# La mesure officielle se fait avec le bouton « Mesure officielle (jury) » de la démo.
exec bash "$(dirname "$(realpath "$0")")/lancer_tout.sh" --sans-mesure
