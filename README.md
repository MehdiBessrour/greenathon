# GREENATHON 1.0 — Coastal-FoundationSeg — équipe chameleons

Segmentation d'instances des déchets côtiers (7 classes : Cardboar, Fabrics, Glass, Metal, Other, Plastic, Wood)
sur images de drone, avec déploiement temps réel sur **Raspberry Pi 5**.

## Modèle officiel et soumission (6 décembre)

- **Modèle officiel : `final_sam2cp_e120_p20`.** C'est un YOLO11n-seg entraîné avec le copier-coller SAM 2 et les hyperparamètres du mini-tuning,
  puis élagué de 20 % (Torch-Pruning) et réentraîné 60 epochs. Le même modèle sert pour la soumission et sur la Raspberry Pi 5.
- Soumission P4 : `submission/chameleons_predictions.json`. Test : mask mAP50-95 0,5059, mIoU 0,5969, COCO AP 0,4991.
- Pi 5 (NCNN FP16, 640x640, `jury.sh`) : 11,06 FPS, p95 101,6 ms, 77,4 °C, 10/10.
- Référence non élaguée `final_sam2cp_e120` : test 0,5244 ; fichier `submission/chameleons_predictions_full_reference.json`, pour le rapport uniquement.
- Perte due à l'optimisation embarquée : `reports/p5_perte_optimisation_embarquee.md`. Résultats P4 : `reports/p4_resultats_test.md`.
- Pour recharger le `.pt` élagué, il faut `scripts/prune_utils.py` (`import prune_utils` avant `YOLO(...)`).

## Tout lancer en une commande (PC Fedora de l'équipe)

```bash
bash lancer_tout.sh          # TOUT : mesure officielle (jury.sh) puis Lab API + n8n, démo p20, tableau de bord et Live Monitor
bash lancer_tout.sh --sans-mesure   # tout sauf la mesure officielle
bash lancer_tout.sh --stop   # tout arrêter
bash lancer_tout.sh --jury   # mesure officielle sur la Pi (après redémarrage de la Pi), puis relance la démo
bash lancer_tout.sh --etat   # état : adresses, température, modèle actif
```

## Contenu

| Dossier | Contenu |
|---|---|
| `dashboard/tuner.html` | Tableau de bord « tuner » (P6) : runs, convergence, mini-tuning Optuna, ablation automatique, Pareto précision–latence–énergie (mesures Pi), workflow. **Un seul fichier, hors ligne.** |
| `pi/` | Kit Raspberry Pi 5 : `live/` (démo en direct), `bench_pi.py`, `run_all.sh`, `setup_pi.sh`, modèles NCNN FP16 (YOLO11n-seg, YOLO26n-seg) et ONNX INT8. (Les images de test ne sont pas dans le dépôt.) |
| `scripts/` | Tous les scripts numérotés (audit, split, équilibrage, entraînement, évaluation, export COCO, SAM 2, export embarqué, tuning…). |
| `configs/` | Configurations YAML de chaque entraînement. |
| `runs/` | `record.json` de chaque run (hyperparamètres, versions, métriques par epoch, évaluation val/test), fichiers COCO `chameleons_predictions.json`, poids légers `best.pt`. |
| `reports/` | Statistiques (CSV), graphiques et planches d'images du rapport, mesures Raspberry Pi (`p5_pi/`). |

## Ouvrir le tableau de bord (sur n'importe quel PC)

```bash
git clone https://github.com/MehdiBessrour/greenathon.git
cd greenathon
xdg-open dashboard/tuner.html      # (Windows : double-clic sur le fichier ; macOS : open dashboard/tuner.html)
```

Les données sont intégrées dans le fichier. Le bouton « Importer des fichiers JSON » permet d'ajouter
d'autres `record.json` ou les `summary.json` de la Pi.

## Démo en direct sur la Raspberry Pi 5 depuis un autre PC

1. Le nouveau PC doit être **autorisé sur la Pi** : il faut ajouter SA clé SSH publique dans
   `~/.ssh/authorized_keys` de la Pi (utilisateur `host`). Sur le nouveau PC :
   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_pi -N ""
   cat ~/.ssh/id_ed25519_pi.pub      # copier cette ligne et l'ajouter sur la Pi :
   ```
   puis, dans un terminal de la Pi : `echo "LA_LIGNE_COPIÉE" >> ~/.ssh/authorized_keys`
2. Lancer la démo (même réseau wifi que la Pi) :
   ```bash
   ssh -i ~/.ssh/id_ed25519_pi host@10.123.72.142
   cd ~/grn && setsid nohup ~/grn/venv/bin/python live/live_server.py --model model_ncnn_yolo26 --run yolo26n_s0 --threads 4 > resultats/live_server.log 2>&1 &
   exit
   ```
3. Ouvrir dans le navigateur : **http://10.123.72.142:8080/**
   (FPS, latence p50/p95, puissance nette, J/image, température, bridage, CPU, RAM, notes du barème, dernière image avec masques).
   Arrêt : bouton « Pause », ou `ssh -i ~/.ssh/id_ed25519_pi host@10.123.72.142 "pkill -f live_server.py"`.

Mesures complètes (≈ 25 min) : `ssh … host@10.123.72.142 "cd ~/grn && bash run_all.sh"` — voir `pi/LISEZMOI.md`.

## Données

Jeu de données TUN-MED-MAR-UAV-LITTER (base1, images originales), licence CC BY 4.0
(Roboflow : rabie1996/base-kqfkj). Les images ne sont pas incluses dans ce dépôt.
