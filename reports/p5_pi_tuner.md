# P5 — Tuner « matériel dans la boucle » pour la Raspberry Pi 5

## Objectif

Gagner des points sur les deux indicateurs embarqués du barème (FPS, latence p95), mesurés sur la carte à 640x640,
**sans ré-entraîner** et **sans changer ce que le modèle prédit** : on optimise uniquement la façon d'exécuter
le modèle (moteur NCNN, threads, mémoire).

## Méthode (script `scripts/16_pi_tuner.py`)

- **Optimiseur de type BOHB** (Falkner et al., 2018) : propositions bayésiennes **TPE** multivariées
  (Bergstra et al., 2011) + élimination successive multi-fidélité **Hyperband** (Li et al., 2018), via Optuna
  (`TPESampler(multivariate=True, group=True, n_startup_trials=6)` + `HyperbandPruner(20, 150, η=3)`).
- **Fidélité** = nombre d'images chronométrées (après chauffe) : 20 → 60 → 150. Les mauvais réglages sont
  arrêtés après 20 images, ce qui permet d'explorer beaucoup plus de réglages dans le même temps.
- **Démarrage à chaud** : l'essai 0 est la config en place (YOLO26n FP16, 4 threads) + 2 variantes proches.
- **Objectif unique** : minimiser la latence p95 bout en bout (lecture + réseau + NMS + masques) ; FPS ≈ 1/latence,
  donc les deux critères du barème progressent ensemble. FPS, p50, W, J/image, température sont enregistrés.
- **Espace de recherche** : modèle (YOLO26n / YOLO11n, NCNN FP16), threads 1–4, options NCNN
  (fp16_arithmetic, packing_layout, winograd, sgemm, lightmode, allocateurs « pool », openmp_blocktime),
  threads OpenCV du post-traitement.
- **Course finale** : les 3 meilleurs + la config en place sont remesurés 2 fois (150 images, ordre alterné),
  on garde la meilleure médiane de p95 (protection contre un essai « chanceux », latence bruitée).
- Travail apparenté : AutoTVM (Chen et al., 2018), modèle de coût appris pour le réglage d'opérateurs.

## Règles (appliquées dans le code)

1. Entrée **640x640**, temps **bout en bout**, pas de cache de résultats.
2. Seuils de post-traitement **inchangés** (conf 0,25 ; NMS 0,7 ; 100 objets max ; masque 0,5).
3. **Prédictions identiques** : au 1er palier, les prédictions de chaque essai sur 20 images sont comparées à la
   référence du même modèle (mêmes objets, mêmes classes, masques à IoU ≥ 0,98) ; sinon l'essai est rejeté.
4. Images de **VALIDATION** uniquement : le test n'est jamais utilisé pour choisir.
5. Chromium fermé et **aucun bridage** (throttled = 0x0) pendant les mesures ; gouverneur CPU non modifié.
6. Config **figée** dans `pi/pi_tuner_best.yaml` avant le jury ; `jury.sh` et la démo en direct la lisent.
7. Le fichier de soumission COCO (P4) garde l'export standard à faible seuil : il n'est pas concerné.

## Résultats

40 essais en 32 min : 7 terminés, 33 arrêtés tôt par Hyperband, 0 rejeté.

| | Config d'avant | Config choisie (essai 16) |
|---|---|---|
| Réglages | YOLO26n FP16, 4 threads, options NCNN par défaut | idem mais **winograd = 0, sgemm = 0** |
| Course finale (val, 150 images, médiane de 2) | p95 166 ms, 6,47 FPS | **p95 140 ms, 8,12 FPS** |
| **Protocole jury** (`jury.sh`, 300 images test, 640x640) | p95 161 ms, 6,53 FPS, 0,51 J/img | **p95 135 ms, 8,12 FPS, 0,50 J/img** |
| Points du barème (FPS + p95) | 4 + 2 = **6 / 10** | 4 + 4 = **8 / 10** |

Explication : pour ce petit modèle sur le Cortex-A76, les implémentations Winograd et SGEMM de NCNN
coûtent plus qu'elles ne rapportent (transformations et mémoire) ; la convolution directe en FP16 est plus rapide.
Les prédictions sont identiques (contrôle du 1er palier).

## Fichiers

- `scripts/16_pi_tuner.py` (tuner), `runs_pi_tuner/pi_tuner_summary.json` (tous les essais), `pi/pi_tuner_best.yaml`.
- Tableau de bord `dashboard/tuner.html`, section « Tuner Raspberry Pi » (convergence, p95 vs J/image).

## Références

- S. Falkner, A. Klein, F. Hutter. *BOHB: Robust and Efficient Hyperparameter Optimization at Scale.* ICML 2018.
- L. Li, K. Jamieson, G. DeSalvo, A. Rostamizadeh, A. Talwalkar. *Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization.* JMLR 2018.
- J. Bergstra, R. Bardenet, Y. Bengio, B. Kégl. *Algorithms for Hyper-Parameter Optimization.* NeurIPS 2011.
- T. Chen et al. *Learning to Optimize Tensor Programs (AutoTVM).* NeurIPS 2018.
