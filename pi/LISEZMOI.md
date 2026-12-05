# P5 — Raspberry Pi 5 (8 Go) : installation, démo en direct, mesures

Modèle : yolo11n-seg entraîné, format **NCNN FP16** (et **ONNX INT8** en option), entrée **640x640**, CPU de la Pi.
Dossier du kit sur la Pi : `~/grn` — environnement Python : `~/grn/venv`.

## 1. Copier le kit du PC vers la Pi (même réseau)

Sur le PC :

```bash
scp -r /home/raki/Desktop/grenathon1.0/work/pi_a_copier/. UTILISATEUR@IP_DE_LA_PI:~/grn/
```

Contenu : `live/` (démo en direct), `bench_pi.py`, `setup_pi.sh`, `run_all.sh`,
`model_ncnn/` (FP16, ~6 Mo), `model_onnx_int8.onnx` (~3,6 Mo), `images_test/` (300 images de NOTRE test, jamais vues).

## 2. Installer (sur la Pi, une seule fois)

```bash
cd ~/grn && bash setup_pi.sh
```

~75 Mo à télécharger (ncnn, onnxruntime, opencv, numpy, psutil — pas de PyTorch).
Si `~/grn/venv` existe déjà, il est réutilisé.

## 3. Démo EN DIRECT pour le jury

Sur la Pi :

```bash
cd ~/grn && ~/grn/venv/bin/python live/live_server.py --threads 4
```

Puis, depuis le navigateur du PC : **http://IP_DE_LA_PI:8080/**

- 20 s de repos au démarrage (mesure de la puissance de base), puis inférence en continu,
  image après image dans l'ordre (vol de drone simulé).
- Affiche : dernière image avec masques et classes ; FPS ; latence p50/p95 (glissante et cumulée) ;
  latence réseau seul ; puissance totale et nette (PMIC) ; J/image ; température ; bridage ;
  fréquence CPU ; charge CPU ; RAM ; détections par image ; modèle et format ; **notes du barème**
  (FPS ≥ 10 → 6 pts, 5–10 → 4, 2–5 → 2 ; p95 < 150 ms → 4, 150–500 → 2, > 500 → 1).
- Boutons : Pause / Reprendre, choix du modèle (NCNN FP16 ↔ ONNX INT8), « Résumé JSON ».
- Tout est enregistré dans `~/grn/resultats/live_<date>.csv` et `live_<date>_summary.json`
  (le résumé s'importe dans `tuner.html` pour la courbe de Pareto).

## 4. Mesures complètes (environ 25 min)

```bash
cd ~/grn && bash run_all.sh
```

NCNN FP16 avec 2, 3 et 4 threads (300 images), ONNX INT8 avec 4 threads, puis 5 min en continu
(chauffe et bridage). Résultats : `resultats/*/summary.json` + tableau récapitulatif.

## 5. Conditions de mesure (à respecter)

- **Ventilateur (Active Cooler) branché** : sans lui, la Pi atteint 83–85 °C au repos et se bride.
- Fermer Chromium et les autres programmes (Chromium prenait jusqu'à 64 % du CPU et faisait chuter les FPS).
- Alimentation officielle 27 W ; pas de périphérique USB inutile.

## 6. Limites à dire au jury

- La puissance vient du PMIC de la Pi (somme des rails internes), pas de la prise murale
  (pas de wattmètre USB-C) : les pertes de l'alimentation ne sont pas comptées.
- Sur un PC (test), les capteurs sont **SIMULÉS** et la page l'affiche en grand.
