#!/bin/bash
# lancer_tout.sh — démarre TOUT depuis ce PC (équipe chameleons, GREENATHON 1.0)
#   - sur le PC : Lab API + n8n (agent), puis le tableau de bord tuner.html dans le navigateur
#   - sur la Raspberry Pi 5 : la démo en direct avec le modèle officiel p20 (~/grn/model_final)
#   - ouvre aussi la démo de la Pi et le Live Monitor (simulation drone) dans le navigateur
#
# Utilisation :
#   bash lancer_tout.sh           TOUT : mesure officielle sur la Pi (jury.sh), puis démo + tableau de bord + Live Monitor
#   bash lancer_tout.sh --sans-mesure   seulement démarrer (sans mesure officielle ; relançable sans doublon)
#   bash lancer_tout.sh --stop    tout arrêter : démo sur la Pi + Lab API et n8n sur le PC
#   bash lancer_tout.sh --jury    mesure officielle sur la Pi (jury.sh arrête la démo), puis relance la démo
#   bash lancer_tout.sh --etat    état rapide
# Dans le navigateur, on peut passer de la page « en direct » au Live Monitor : une seule inférence tourne à la fois
# (l'une s'arrête, l'autre reprend). Aucun mot de passe : clé SSH ~/.ssh/id_ed25519_pi.

# ---- Réglages (modifiables) ----
IP=10.123.72.142                      # adresse de la Pi sur le wifi
USER_PI=host
KEY=$HOME/.ssh/id_ed25519_pi
W=/home/raki/Desktop/grenathon1.0/work
ATTENTE_MAX=60                        # secondes maximum pour attendre que les pages répondent

PI=$USER_PI@$IP
SSH="ssh -i $KEY -o BatchMode=yes -o ConnectTimeout=8 $PI"
SSH_FOND="ssh -f -i $KEY -o BatchMode=yes -o ConnectTimeout=8 $PI"   # -f : ne pas garder la connexion ouverte pour la démo
DEMO='cd ~/grn && setsid nohup ~/grn/venv/bin/python live/live_server.py --run final_sam2cp_e120_p20 --port 8080 > resultats/live_server.log 2>&1 < /dev/null &'

ouvrir () { setsid xdg-open "$1" >/dev/null 2>&1 < /dev/null & }
repond () { curl -s -o /dev/null --max-time 3 "$1"; }          # vrai si l'adresse répond

# Vérifier que la Pi répond (ping puis SSH)
pi_ok () {
  if ! ping -c 1 -W 2 $IP >/dev/null 2>&1; then
    echo "La Pi ne répond pas au ping ($IP). Vérifier : Pi allumée, même wifi que le PC, adresse IP en haut du script."
    return 1
  fi
  if ! $SSH 'echo ok' >/dev/null 2>&1; then
    echo "La Pi répond au ping mais pas en SSH ($PI, clé $KEY). Vérifier la clé SSH (voir README)."
    return 1
  fi
  return 0
}

demo_on () { $SSH 'pgrep -f "[l]ive/live_server.py" >/dev/null'; }
demo_start () { if demo_on; then echo "Démo : déjà en marche sur la Pi."; else $SSH_FOND "$DEMO" >/dev/null 2>&1 < /dev/null && sleep 2 && echo "Démo : lancée sur la Pi."; fi; }
demo_stop () { $SSH 'P=$(pgrep -f "[l]ive/live_server.py"); if [ -n "$P" ]; then kill -TERM $P; echo "Démo : arrêtée sur la Pi."; else echo "Démo : déjà arrêtée."; fi'; }

recap () {
  echo
  echo "================ Récapitulatif ================"
  if pi_ok >/dev/null; then
    echo "Pi            : $($SSH 'vcgencmd measure_temp | cut -d= -f2; vcgencmd get_throttled | cut -d= -f2' | tr '\n' ' ') (température, bridage)"
    echo "Modèle actif  : ~/grn/model_final  md5 $($SSH 'md5sum ~/grn/model_final/model.ncnn.bin | cut -c1-8')  (p20 = a3ce8c8f)"
    demo_on && echo "Démo          : EN MARCHE" || echo "Démo          : arrêtée"
  else
    echo "Pi            : injoignable ($IP)"
  fi
  for u in "http://$IP:8080/" "http://$IP:8080/simulation" "http://127.0.0.1:8787/api/status" "http://127.0.0.1:5678/"; do
    repond "$u" && echo "OK            : $u" || echo "ne répond pas : $u"
  done
  echo "Tableau de bord : $W/dashboard/tuner.html"
  echo "Tout arrêter    : bash $(realpath "$0") --stop"
  echo "Mesure du jury  : redémarrer la Pi, puis  bash $(realpath "$0") --jury"
  echo "==============================================="
}

case "$1" in
  --stop)
    pi_ok && demo_stop
    systemctl --user stop grn-lab-api 2>/dev/null && echo "Lab API : arrêté."
    podman stop grn-n8n >/dev/null 2>&1 && echo "n8n : arrêté."
    exit 0 ;;
  --jury)
    pi_ok || exit 1
    # démarrer ce qui manque (Lab API + n8n), sans ouvrir de nouveaux onglets
    { repond http://127.0.0.1:8787/api/status && repond http://127.0.0.1:5678/; } || bash $W/automation/start_lab.sh < /dev/null >/dev/null 2>&1
    echo "Mesure officielle sur la Pi (environ 1 min ; la démo s'arrête pendant la mesure, puis reprend toute seule)."
    echo "Le résultat s'affiche aussi dans la démo (http://$IP:8080/), dans les mêmes tuiles."
    # jury_bouton.sh = jury.sh + résultat pour la page de démo + relance de la démo
    $SSH 'bash ~/grn/jury_bouton.sh > /dev/null 2>&1 < /dev/null; grep -v "^Relancer" ~/grn/resultats/jury_bouton.txt'
    sleep 3; repond "http://$IP:8080/" && echo "Démo : relancée." || demo_start
    exit 0 ;;
  --etat)
    recap; exit 0 ;;
esac

MESURE=1
{ [ "$1" = "--sans-mesure" ] || [ "$1" = "--demo" ]; } && MESURE=0

echo "=== 1) PC : Lab API + n8n ==="
if repond http://127.0.0.1:8787/api/status && repond http://127.0.0.1:5678/; then
  echo "Lab API et n8n : déjà en marche."
else
  bash $W/automation/start_lab.sh < /dev/null || echo "ATTENTION : start_lab.sh a signalé un problème (le tableau de bord marche quand même hors ligne)."
fi

echo "=== 2) Raspberry Pi 5 ==="
if pi_ok; then
  if [ $MESURE = 1 ]; then
    echo "Mesure officielle (jury.sh, environ 1 min) : la démo est arrêtée pendant la mesure."
    echo "(Conseil : redémarrer la Pi juste avant, et ne rien ouvrir dessus.)"
    $SSH 'bash ~/grn/jury.sh'                      # affiche le tableau officiel (FPS, latence, énergie, température, score)
  fi
  demo_start                                       # puis démo en direct avec p20 (segmentation + Live Monitor)
fi

echo "=== 3) Attente des pages (max $ATTENTE_MAX s) ==="
for i in $(seq 1 $((ATTENTE_MAX / 2))); do
  repond "http://$IP:8080/" && repond "http://$IP:8080/simulation" && repond http://127.0.0.1:8787/api/status && repond http://127.0.0.1:5678/ && break
  sleep 2
done

echo "=== 4) Ouverture dans le navigateur ==="
ouvrir "$W/dashboard/tuner.html"
ouvrir "http://$IP:8080/"
# Le Live Monitor n'est PAS ouvert automatiquement : un seul onglet Live Monitor ouvert suffit à couper la page
# « en direct » (une seule inférence à la fois). On l'ouvre avec le bouton « Live Monitor » de la démo.
recap
