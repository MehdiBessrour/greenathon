---
name: foundation-teacher-student-seg
description: Rigorous pipeline for instance segmentation with a foundation-model teacher (SAM 2) and a light student (YOLO-seg) - dataset audit and leakage detection, grouped split, mandatory class balancing (repeat factor), SAM 2 mask refinement vs SAM 2 copy-paste of weak classes, validation-only selection, ablation with 3 seeds and honest statistics, COCO RLE submission. Use for segmentation challenges, drone/UAV litter datasets, or any "teacher -> student" foundation-model contribution.
version: 1.0.0
updated: 2026-12-06
source_project: GREENATHON 1.0 Coastal-FoundationSeg - scripts 01-08, 08b, 11, 15 in /home/raki/Desktop/grenathon1.0/work/scripts
---

# Teacher (SAM 2) -> student (YOLO-seg), done rigorously

## Data first
1. **Audit** (script 01): counts per class/split, object areas, filename patterns (video windows, DJI tiles, frame patches)
   -> source groups. Our official split leaked: 161/179 test images shared a source photo with train (89.9 %).
2. **Grouped split** (02): split by source group (411 groups) -> 2481/608/587, no shared group. Never trust a Roboflow split.
3. **Balancing** (03, mandatory): LVIS repeat-factor sampling on TRAIN only (factor 1.11-1.91); val/test untouched.
4. Visual checks of masks after every transform (planches JPG).

## Teacher usages tried (measure each in the ablation)
- **SAM 2 refinement** (box prompt -> new mask, keep if IoU >= 0.5): replaced 99.5 %; median IoU vs human 0.874 ->
  val 0.450 vs baseline 0.514. Cleaner masks but different from the annotators' style -> HURTS. Strict IoU >= 0.85: 0.493. Rejected.
- **SAM 2 copy-paste of weak classes** (15): take SAM 2 cut-outs with IoU >= 0.85 of the 3 weakest val classes and paste
  them into other train images (Fabrics +283, Other +208, Wood +157). Kept; alone within noise (0.518 +/- 0.003 vs 0.514 +/- 0.009).
- Final gain (+0.031 val, +0.036 test) came from copy-paste + tuned hyperparameters + 120 epochs together; say so.

## Protocol rules
- Select on VALIDATION only (best epoch, method, hyperparams, pruning); test only for report/submission.
- Baseline and main variant with 3 seeds; report mean +/- std; other ablation rows 1 seed (label n).
- Record everything per run in `record.json` (config, versions, seed, per-epoch metrics, val/test eval incl. per class,
  mIoU at conf 0.25, small-object recall < 1024 px^2, false alarms/image).
- Submission: COCO JSON with RLE masks; verify with pycocotools (all images, all classes, AP recomputed).
- If the embedded model differs (pruned), submit THE SAME model as on the board or declare the loss clearly.

## Results to quote (mask mAP50-95, test / val)
baseline 0.488+/-0.007 / 0.514+/-0.009; SAM2 refine 0.433 / 0.450; strict 0.462 / 0.493; sam2cp 0.493+/-0.013 / 0.518+/-0.003;
YOLO26n 0.484 / 0.508; final full 0.5244 / 0.5445; pruned p20 (official) 0.5059 / 0.5425 (COCO AP 0.4991).

## Gotchas
- Ultralytics eval predicting a whole list at once can OOM a 4 GB GPU: predict in chunks of 8.
- Keep GPU training queues as systemd user units; one job at a time; never interrupt seeds for side experiments.

## Update this skill
See `~/.claude/skills/_maintenance/UPDATE.md`.
