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

## Modèle embarqué officiel (depuis le 06/12, 06:40) : modèle ÉLAGUÉ p20

- `model_final/` = modèle **élagué 20 %** (Torch-Pruning, réentraîné 60 epochs), 4,4 Mo, 9,0 GFLOPs.
  jury.sh : **11,06 FPS, p95 101,6 ms, 77,4 °C, 10/10 pts** (06:37 ; énergie 0,41–0,46 J/image selon la mesure).
- `model_full/` = modèle final **complet** non élagué (final_sam2cp_e120), 5,6 Mo, 10,4 GFLOPs : 10,6 FPS, p95 97–107 ms.
- Perte de précision due à l'élagage (déclarée dans le rapport) : val NCNN 0,5515 → 0,5370 ; test 0,5244 → 0,5059.
- **Revenir au modèle complet en une commande :**
  `cd ~/grn && rm -rf model_final && cp -r model_full model_final`
- Repasser au modèle élagué : `cd ~/grn && rm -rf model_final && cp -r model_p20 model_final`

## Avant le jury (IMPORTANT)

1. **Redémarrer la Pi** juste avant la mesure (`sudo reboot`), puis attendre 1 minute.
2. Ne **rien ouvrir sur la Pi** : pas de Chromium, pas de terminal graphique inutile. Regarder la démo depuis
   un PC ou un téléphone (http://IP_DE_LA_PI:8080/).
3. Lancer `bash ~/grn/jury.sh` : il vérifie tout seul qu'aucun autre calcul ne tourne, que la charge CPU au repos
   est < 0,5 et que la température est < 65 °C (il attend jusqu'à 60 s sinon), puis mesure.

Pourquoi : le 5 décembre au soir, un **programme de test resté actif en arrière-plan** (un essai lancé par SSH
dont la connexion avait été coupée, qui continuait de calculer sans fin) occupait environ 3 cœurs.
Toutes nos mesures entre 20h47 et le redémarrage ont été ralenties : réseau 110–140 ms au lieu de 84 ms,
6 à 8 FPS au lieu de 10,7. Après redémarrage : **10,74 FPS, p95 95 ms (10/10 pts)**.
À retenir : un programme lancé par SSH peut **survivre** à la coupure de la connexion ; un redémarrage remet
la Pi dans un état propre.

## 5. Conditions de mesure (à respecter)

- **Ventilateur (Active Cooler) branché** : sans lui, la Pi atteint 83–85 °C au repos et se bride.
- Fermer Chromium et les autres programmes (Chromium prenait jusqu'à 64 % du CPU et faisait chuter les FPS).
- Alimentation officielle 27 W ; pas de périphérique USB inutile.

## 6. Limites à dire au jury

- La puissance vient du PMIC de la Pi (somme des rails internes), pas de la prise murale
  (pas de wattmètre USB-C) : les pertes de l'alimentation ne sont pas comptées.
- Sur un PC (test), les capteurs sont **SIMULÉS** et la page l'affiche en grand.
