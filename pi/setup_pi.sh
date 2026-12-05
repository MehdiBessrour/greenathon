#!/bin/bash
# setup_pi.sh — installation minimale sur Raspberry Pi OS 64 bits (Bookworm), à lancer SUR la Pi,
# depuis le dossier du kit (~/grn). Environnement Python : ~/grn/venv (créé s'il n'existe pas).
# Téléchargements (~75 Mo, pas de PyTorch) : ncnn (~5 Mo), onnxruntime (~15 Mo),
#   opencv-python-headless (~36-40 Mo), numpy (~15 Mo), psutil (<1 Mo).
# vcgencmd (puissance / température / bridage) est déjà dans Raspberry Pi OS.
set -e
cd "$(dirname "$0")"
uname -m | grep -q aarch64 || { echo "Il faut un système 64 bits (aarch64)"; exit 1; }
[ "$(getconf LONG_BIT)" = "64" ] || echo "ATTENTION : espace utilisateur 32 bits détecté (préférer Raspberry Pi OS 64 bits)"
V=$HOME/grn/venv
[ -x $V/bin/python ] || python3 -m venv $V
$V/bin/pip install --upgrade pip
$V/bin/pip install ncnn onnxruntime numpy opencv-python-headless psutil
$V/bin/python -c "import ncnn, onnxruntime, cv2, numpy, psutil; print('OK ncnn', ncnn.__version__, '| onnxruntime', onnxruntime.__version__, '| opencv', cv2.__version__)"
vcgencmd measure_temp && vcgencmd get_throttled && vcgencmd pmic_read_adc | head -2 || echo "ATTENTION : vcgencmd indisponible (puissance non mesurée)"
echo "Installation terminée."
echo "  Démo en direct : $V/bin/python live/live_server.py   puis ouvrir http://$(hostname -I | cut -d' ' -f1):8080/ depuis le PC"
echo "  Mesures complètes : bash run_all.sh"
