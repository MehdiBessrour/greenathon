# Perte de précision due à l'optimisation embarquée (déclaration)

Modèle embarqué officiel (Raspberry Pi 5) : **final_sam2cp_e120_p20**, le modèle final élagué de 20 % (Torch-Pruning)
puis réentraîné 60 epochs, exporté en NCNN FP16, entrée 640 x 640.
Soumission P4 (`submission/chameleons_predictions.json`) : **le même modèle p20** que sur la carte (choix de l'équipe, 06/12 06:42).
Le modèle complet sert de référence dans le rapport (`submission/chameleons_predictions_full_reference.json`).

| mAP50-95 masques | Final complet | Élagué p20 | Écart |
|---|---|---|---|
| Validation, PyTorch | 0,5445 | 0,5425 | −0,0020 |
| Validation, NCNN FP16 (format sur la carte) | 0,5515 | 0,5370 | **−0,0145** |
| Test, PyTorch (rapport) | 0,5244 | 0,5059 | **−0,0185** |
| Test, COCO (pycocotools, fichier de prédictions) | 0,5084 | 0,4991 | −0,0093 |

Perte due à l'export FP16 seul (même modèle, validation) : final complet 0,5445 → 0,5515 (+0,0070) ; p20 0,5425 → 0,5370 (−0,0055).
Le protocole est Ultralytics val sur la validation, batch 1 pour NCNN. L'écart PyTorch/NCNN du modèle complet vient en partie de ce protocole (batch, letterbox).

Gain embarqué de p20 par rapport au final complet :
- même configuration d'exécution (`pi_tuner_best.yaml`) ;
- course de 2 x 300 images val : 11,07 contre 10,56 FPS, p95 101 contre 107 ms, 0,418 contre 0,474 J/image, 78,8 contre 79,3 °C ;
- complexité : 9,00 contre 10,36 GFLOPs, 2,12 M contre 2,86 M paramètres ;
- taille : 4,4 contre 5,6 Mo en NCNN.

Mesure officielle de p20 (`jury.sh`, 300 images test, 06/12 06:37) : 11,06 FPS, p50 88,8 ms, p95 101,6 ms, 0,457 J/image,
5,05 W nets, 77,4 °C, RAM 107 Mo. Score embarqué : 10/10.
Une mesure précédente de p20 (06:24) donnait 11,05 FPS et 0,409 J/image : l'énergie varie de ±0,05 J d'une mesure à l'autre.

Livrables : `export/final_sam2cp_e120/` (modèle complet en .pt, .onnx et NCNN) et `export/final_sam2cp_e120_p20/`
(p20 en .pt, .onnx et NCNN, plus `prune_utils.py`, nécessaire pour recharger le .pt élagué).
