# Figures du rapport (PNG 300 dpi + PDF)

Générées par `scripts/19_report_figures.py` à partir des mesures réelles.

| Fichier | Titre | Ce qu'elle montre | Source |
|---|---|---|---|
| `tuner1_convergence` | Tour 1 : convergence de la latence p95 | p95 de chaque essai (croix = arrêté tôt par Hyperband, valeur au dernier palier atteint) et meilleur p95 cumulé. Mesures faites pendant la période où la Pi était ralentie (voir history/NOTE.md). | scripts/19_report_figures.py |
| `tuner1_budget_hyperband` | Tour 1 : budget Hyperband par essai | Nombre d'images chronométrées pour chaque essai : la plupart des réglages sont arrêtés après 20 images. | scripts/19_report_figures.py |
| `tuner2_pareto` | Tour 2 : front de Pareto J/image vs FPS | Essais du tour 2 (vert = respecte FPS ≥ 10,3 et p95 ≤ 145 ms), front de Pareto, points du tour 1 réinjectés (gris). | scripts/19_report_figures.py |
| `tuner2_hypervolume` | Tour 2 : hypervolume vs essai | Progression de l'hypervolume du front faisable. | scripts/19_report_figures.py |
| `tuners_importance_parametres` | Importance des paramètres (tours 1 et 2) | PED-ANOVA (Watanabe et al., IJCAI 2023, implémenté dans Optuna ; fANOVA demanderait scikit-learn, non installé). | scripts/19_report_figures.py |
| `p1_repartition_classes` | Répartition des classes avant/après équilibrage | Instances par classe dans le train (val et test inchangés). | scripts/03_balance.py + 19_report_figures.py |
| `entrainement_courbes` | Courbes d'entraînement | mAP50-95 des masques sur la validation à chaque epoch, pour chaque run. | scripts/19_report_figures.py |
| `p3_ablation` | Ablation P3 (moyenne ± écart-type des graines) | mAP50-95 masques par méthode ; n = nombre de graines. Choix sur la validation, test pour le rapport. | scripts/19_report_figures.py |
| `ap_par_classe` | AP par classe baseline vs final | mAP50-95 masques par classe. | scripts/19_report_figures.py |
| `pareto_officiel_precision_latence_energie` | Pareto officiel précision–latence–énergie | Mesures réelles sur la Pi (après redémarrage) ; précision = mAP masques TEST du modèle/format (export mesuré sur PC pour les variantes de format) ; cercle orange = non dominé sur les 3 objectifs. | scripts/19_report_figures.py |
| `pi_progression` | Progression Pi (FPS, p95, J/image) | Étapes successives ; barres grises = mesures faites pendant que la Pi était ralentie (processus de test resté actif). | scripts/19_report_figures.py |
| `p3_exemples_sam2_copier_coller` | Exemples SAM 2 copier-coller | Vert : masques humains ; rouge : objets collés (découpes SAM 2, IoU ≥ 0,85). | copie de reports/p3_sam2cp_examples.jpg |
| `p3_sam2_raffinement_exemples` | SAM 2 raffinement (masques les plus changés) | Gauche : masque humain ; droite : masque SAM 2. | copie de reports/p3_sam2_grid_2_most_changed.jpg |
| `p6_workflow_n8n` | Schéma du workflow de l'agent n8n | Agent scientifique (P6). | copie de automation/workflow_diagram.png |
| `p6_pareto_agent` | Pareto calculé par l'agent n8n | Campagne automatique de 02h57. | copie de automation/pareto.png |
| `p1_verification_masques_augmentation` | Vérification visuelle des masques | Paires source / copie augmentée (flip/rotation). | copie de reports/p1_mask_check_2_augment.jpg |
| `final_matrice_confusion` | Matrice de confusion normalisée (validation) | Ultralytics val, modèle final, validation. | scripts/19_report_figures.py --with-val-plots |
| `final_courbe_PR_masques` | Courbes précision–rappel des masques (validation) | Ultralytics val, modèle final, validation. | scripts/19_report_figures.py --with-val-plots |
| `final_courbe_F1_masques` | Courbe F1 des masques (validation) | Ultralytics val, modèle final, validation. | scripts/19_report_figures.py --with-val-plots |
| `final_exemples_predictions` | Exemples qualitatifs du modèle final (test) | 8 images de test tirées au hasard (graine 7), conf 0,25. | scripts/19_report_figures.py --with-val-plots |
| `tour3_elagage_cout` | Tour 3 : coût des modèles élagués | GFLOPs, latence réseau p50 et J/image mesurés sur la Pi (150 images val x 2 passages, médiane) ; poids non réentraînés (la vitesse du réseau ne dépend pas des valeurs des poids). | scripts/19_report_figures.py |
| `tour3_pareto_precision_energie_flops` | Tour 3 : Pareto précision–énergie–FLOPs | Modèle final vs élagué 20 % réentraîné (60 epochs) ; ronds = PyTorch, carrés = format NCNN FP16 déployé (validation). | scripts/19_report_figures.py |
