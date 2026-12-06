# Automation Lab — agent scientifique n8n (P6)

Agent d'expérimentation qui **lance automatiquement des campagnes de mesures réelles** sur la Raspberry Pi 5,
calcule les **statistiques et ablations**, puis le **front de Pareto précision–latence–énergie**.
n8n est l'orchestrateur ; le tableau de bord existant (`dashboard/tuner.html`, section « 6. Automation Lab »)
reste l'interface. On n'a pas besoin d'ouvrir l'éditeur n8n pour lancer une campagne.

## Architecture

```
tuner.html (bouton Démarrer)
   └─> Lab API (PC, 127.0.0.1:8787, lab_api.py)  ── seul composant qui a la clé SSH de la Pi
          └─> n8n webhook /webhook/greenathon-lab  (PC, Podman, réseau local uniquement)
                 ├─ Valider la demande (640x640, batch 1)
                 ├─ Santé de la Pi (température, RAM, bridage, sous-tension, verrou)
                 ├─ Planifier (moteurs x précisions x threads x répétitions, fichiers réellement présents)
                 ├─ Boucle 1 par 1 : Continuer ? -> Température (>= 70 °C : attendre 60 s) -> Mesure réelle -> Valider
                 ├─ Précision (validation) par modèle/format
                 └─ Analyse : statistiques, ablations, Pareto 3 objectifs, recommandation
          (workflow séparé « Gestion des erreurs » : journalise et passe l'agent en « Échec »)
```

Schéma : `workflow_diagram.png`. Workflows n8n exportés : `scientific_agent_workflow.json`, `error_handler_workflow.json`.

## Règles appliquées dans le code

- Mesures **réelles** uniquement ; une valeur non mesurée vaut `null`, jamais inventée.
- 640x640, batch 1, chauffe puis images chronométrées ; latence **locale** (lecture + réseau + NMS + masques),
  sans le temps SSH ni n8n.
- **Une seule mesure à la fois** sur la Pi (verrou côté PC + détection d'une autre mesure sur la Pi).
- Sécurité thermique : < 70 °C on lance ; à partir de 70 °C on attend ; à 80 °C la mesure en cours est arrêtée.
  Bridage ou sous-tension : on s'arrête et on l'enregistre. Délai maximal par mesure, annulation propre.
  (Ces seuils sont des réglages prudents du contrôleur, pas des exigences du jury.)
- Aucune modification automatique de fréquence, tension ou configuration système.
- Précision = **mAP50-95 des MASQUES** (pas des boîtes), sur la **validation** ; le test officiel reste à part.
- Énergie : puissance du PMIC de la Pi 5 (repos soustrait) ; pas de wattmètre externe.

## Lancer

```bash
bash work/automation/start_lab.sh          # Lab API + n8n (importe et active les workflows)
xdg-open work/dashboard/tuner.html         # section « Automation Lab » -> « Démarrer les expériences automatiques »
```

Si n8n n'est pas démarré, le Lab API exécute la **même logique** avec son orchestrateur Python intégré (mode « python »).

## Fichiers produits

| Fichier | Contenu |
|---|---|
| `experiment_config.json` | configuration de la dernière campagne |
| `experiment_results.json` | toutes les configurations agrégées, Pareto, recommandations, ablations |
| `benchmark_results.csv` | une ligne par mesure (FPS, latences moyenne/p50/p95/min/max, W, J/image, FPS/W, température, RAM…) |
| `ablation.csv` | ablations embarquées (ONNX vs NCNN, FP32 vs FP16 vs INT8, threads, YOLO11 vs YOLO26) + ablation scientifique (baseline vs SAM 2) |
| `pareto.json`, `pareto.png` | front non dominé (mAP val, p95, J/image) et configurations recommandées |
| `agent_logs.json` | journal de l'agent |
| `experiments/<id>/` | état complet + mesures brutes (latences par image) de chaque campagne |

## Restaurer les workflows

```bash
podman exec grn-n8n n8n import:workflow --input=/workflows/error_handler_workflow.json
podman exec grn-n8n n8n import:workflow --input=/workflows/scientific_agent_workflow.json
```
(les fichiers JSON sont régénérés par `python work/automation/make_workflows.py`)

## Démonstration au jury

1. `bash work/automation/start_lab.sh`, puis ouvrir `dashboard/tuner.html`, section 6.
2. Cliquer **Démarrer les expériences automatiques** : statut « En cours », progression, journal en direct.
3. L'agent vérifie la Pi, planifie, mesure chaque configuration l'une après l'autre (refroidissement si besoin).
4. À la fin : tableau d'ablation, front de Pareto et **configuration recommandée**, puis **Exporter les résultats**.
