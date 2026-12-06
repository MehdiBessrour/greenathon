#!/bin/bash
# start_lab.sh — démarre l'agent scientifique sur le PC : Lab API (127.0.0.1:8787) + n8n (127.0.0.1:5678, Podman)
# et importe/active les 2 workflows. Aucune clé SSH ni identifiant n'est donné à n8n.
set -e
A=/home/raki/Desktop/grenathon1.0/work/automation
IMG=docker.io/n8nio/n8n@sha256:7281f487a2a31e0ecc9cb475f99893da3ec02340901d10bc2479b03ee0a4bf29
# 1) Lab API (service utilisateur)
systemctl --user is-active --quiet grn-lab-api || systemd-run --user --unit=grn-lab-api \
  /home/raki/Desktop/grenathon1.0/work/.venv_cu124/bin/python $A/lab_api.py
# 2) n8n (réseau de l'hôte pour joindre le Lab API en 127.0.0.1 ; données persistantes dans automation/n8n_data)
mkdir -p $A/n8n_data
if ! podman container exists grn-n8n; then
  podman run -d --name grn-n8n --network host --userns=keep-id -v $A/n8n_data:/home/node/.n8n:Z \
    -v $A:/workflows:ro,Z -e GENERIC_TIMEZONE=Africa/Tunis -e TZ=Africa/Tunis -e N8N_HOST=127.0.0.1 -e N8N_LISTEN_ADDRESS=127.0.0.1 \
    -e N8N_SECURE_COOKIE=false -e N8N_DIAGNOSTICS_ENABLED=false -e N8N_PERSONALIZATION_ENABLED=false \
    -e N8N_RUNNERS_ENABLED=true $IMG
  sleep 15
  podman exec grn-n8n n8n import:workflow --input=/workflows/error_handler_workflow.json
  podman exec grn-n8n n8n import:workflow --input=/workflows/scientific_agent_workflow.json
  podman restart grn-n8n
else
  podman start grn-n8n
fi
echo "Lab API : http://127.0.0.1:8787/api/status | n8n : http://127.0.0.1:5678 | webhook : /webhook/greenathon-lab"
