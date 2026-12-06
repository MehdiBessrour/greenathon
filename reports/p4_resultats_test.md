# P4 — Résultats sur le jeu de test (587 images jamais vues)

**Fichier officiel soumis** : `submission/chameleons_predictions.json`. Il contient les prédictions du modèle **final_sam2cp_e120_p20**
(YOLO11n-seg, copier-coller SAM 2, élagué de 20 %, réentraîné 60 epochs), le même modèle que sur la Raspberry Pi 5.
Vérifications : format COCO, masques RLE, 7 classes (1-7), 587/587 images, 6 525 prédictions.

| Modèle | mask mAP50-95 (Ultralytics) | mask mAP50 | mIoU (conf 0,25) | COCO AP (pycocotools) | Petits déchets (rappel) |
|---|---|---|---|---|---|
| **p20, officiel** | **0,5059** | 0,6742 | 0,5969 | **0,4991** (AP50 0,6617) | 23/37 = 0,622 |
| Modèle complet, référence | 0,5244 | 0,7063 | 0,6262 | 0,5084 (AP50 0,6773) | 21/37 = 0,568 |

Validation, sur laquelle les choix sont faits : p20 0,5425 (mIoU 0,6206), modèle complet 0,5445 (mIoU 0,6166).
Le fichier `submission/chameleons_predictions_full_reference.json` sert uniquement au rapport (il n'est pas soumis).
Perte due à l'optimisation embarquée : voir `p5_perte_optimisation_embarquee.md`.
