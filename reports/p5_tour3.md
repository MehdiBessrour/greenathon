# Tour 3 — optimisation « runtime » (irace) et « modèle » (élagage structuré)

Toutes les valeurs sont mesurées. Le choix se fait sur la VALIDATION ; le test est donné pour le rapport uniquement.

## A. Runtime : course itérée (irace / F-Race, `20_pi_tuner_r3_irace.py`)
- Espace réduit, réutilisant l'historique des tours 1 et 2 (transfert). Friedman + Nemenyi, instances de 25 images val.
- Finale (300 images val, 2 passages) : réglage actuel 10,54–10,55 FPS / p95 104–105 ms ; élite du tour 2 10,54–10,57 FPS / p95 102–107 ms. **Aucune différence.**
- Le script s'est arrêté avant d'écrire son résumé : son filtre a rejeté les 4 mesures finales à cause du bit `0x80000`. Ce bit est
  « mémorisé depuis le démarrage » (la limite douce de 80 °C a été atteinte au moins une fois), il ne signale pas un bridage en cours.
  `pi_tuner_best.yaml` est **inchangé**.

## B. Modèle : élagage structuré des canaux (Torch-Pruning 1.6.1, DepGraph — Fang et al., CVPR 2023)
- Scripts : `21_prune.py` (élagage), `22_prune_finetune.py` (réentraînement, sans reconstruction depuis le yaml),
  `23_prune_race.py` (mesures Pi), `prune_utils.py`.
- Critère : norme L2 du groupe couplé. Non élagués : tête Segment (proto et détection), attention C2PSA et couches 0–3.
  Une analyse de sensibilité couche par couche montre que les couches 1–3 font chuter le score (10 % sur la couche 2 : 0,93 → 0,10).
- Les blocs C3k2 sont convertis (cv1 coupé en deux convolutions, sortie identique à 4e-4 près) pour que DepGraph suive le découpage.

| Ratio | GFLOPs | Params | Réseau p50 Pi, canaux par 4 | Réseau p50 Pi, canaux par 8 |
|---|---|---|---|---|
| 0 % (final) | 10,36 | 2,86 M | 86,5 ms | 86,4 ms |
| 20 % | 9,00 | −25,8 % | 92,7 ms (plus lent) | 81,6 ms |
| 30 % | 8,49 | −34,3 % | 86,1 ms | 78,6 ms |
| 40 % | 8,14 | −42,9 % | — | 76,7 ms |

Leçon : avec FP16, NCNN range les canaux par paquets de 8. Arrondir les canaux à 4 annule le gain ; les arrondir à 8 le rend réel.

### Réentraînement de p20 (données sam2cp, hyperparamètres du modèle final)
| Essai | mAP50-95 masques VAL (PyTorch) |
|---|---|
| sans réentraînement | ≈ 0 (effondrement) |
| 30 epochs | 0,5375 |
| + 20 epochs à lr 0,002 depuis le meilleur | 0,5243 (moins bien) |
| **60 epochs depuis le modèle élagué** | **0,5425** (seuil 0,540) |

### Course finale sur la Pi (2 × 300 images val, médianes, réglages `pi_tuner_best.yaml`)
| Modèle | FPS | p95 | J/image | W net | T max |
|---|---|---|---|---|---|
| final | 10,56 | 106,7 ms | 0,475 | 5,02 | 79,3 °C |
| p20 (60 ep) | 11,07 | 101,2 ms | 0,419 | 4,64 | 78,8 °C |

`jury.sh model_p20` (300 test) : 11,05 FPS, p95 101,3 ms, 0,409 J, 77,4 °C, score embarqué 10/10 (`p5_pi/jury_062446_p20`).

### Précision dans le format déployé (NCNN FP16, validation, même protocole pour les deux modèles)
- final : 0,5515 ; p20 : 0,5370. L'écart est de −0,0145, au-delà de la tolérance de 0,005.
- Pour mémoire (TEST, rapport seulement, PyTorch) : final 0,5244, p20 0,5059.

## Décision (mise à jour 06/12, 06:36, Akrem)
**Le modèle élagué p20 devient le modèle EMBARQUÉ officiel.** Il est dans `~/grn/model_final`, avec la même configuration d'exécution.
jury.sh à 06:37 : 11,06 FPS, p95 101,6 ms, 77,4 °C, 10/10.
Le modèle complet est conservé dans `~/grn/model_full` ; le retour en arrière tient en une commande (voir LISEZMOI).
Soumission P4 (06:42, Akrem) : les prédictions de **p20**, c'est-à-dire le même modèle que sur la carte ; le modèle complet sert de référence.
La perte de précision est déclarée dans `p5_perte_optimisation_embarquee.md`.
