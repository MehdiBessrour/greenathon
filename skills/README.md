# Skills Claude Code issus du projet (savoir réutilisable)

Copie des skills personnels (`~/.claude/skills`) créés à la fin de GREENATHON 1.0.
Installation sur un autre PC : `mkdir -p ~/.claude/skills && cp -r skills/*/ ~/.claude/skills/`

| Skill | Contenu |
|---|---|
| edge-seg-raspberry-pi5 | déploiement YOLO-seg NCNN FP16 sur Pi 5, masques rapides, mesure jury, démo, pièges |
| embedded-runtime-tuning | BOHB, MOTPE avec contraintes et démarrage à chaud, irace, mini-tuning Optuna |
| yolo-structured-pruning | élagage Torch-Pruning DepGraph de YOLO-seg (C2f, sensibilité, canaux par 8, réentraînement) |
| foundation-teacher-student-seg | audit et fuite, split groupé, équilibrage, SAM 2 professeur, ablation et graines |
| hackathon-ml-delivery | agent n8n, tableaux de bord, lanceur unique, rapport LaTeX, livrables, honnêteté |
| skills-maintenance | mise à jour versionnée : `python3 skills-maintenance/scripts/update_skill.py list / check / refresh / bump / backup` |
