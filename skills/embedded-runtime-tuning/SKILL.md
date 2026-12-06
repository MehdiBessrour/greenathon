---
name: embedded-runtime-tuning
description: Auto-tune the EXECUTION settings of a model on an edge device (threads, NCNN flags, affinity, OpenMP, post-processing) with real on-device measurements - BOHB (TPE+Hyperband), constrained multi-objective MOTPE with warm start, iterated racing (irace/F-Race with Friedman+Nemenyi), plus a training-hyperparameter mini-tune with Optuna TPE. Use when the user wants to push FPS/latency/energy of an embedded model without retraining, or to tune hyperparameters fast under a time budget.
version: 1.0.0
updated: 2026-12-06
source_project: GREENATHON 1.0 - scripts 13, 16, 18, 20 in /home/raki/Desktop/grenathon1.0/work/scripts
---

# Embedded runtime tuning (measured on device)

## Ground rules
- Objective measured ON the device, end-to-end, VALIDATION images only; every trial must give predictions identical to the
  reference (IoU check) or it is rejected; one measurement at a time; pause when temp >= 70 degC; no overclock/boot config.
- Freeze the winner in one YAML read by every tool (bench, live demo, jury script). Never tune on the test set.
- Log every trial (params, fidelity, FPS, p50, p95, J/img, W, temp, state pruned/infeasible, timestamp) to CSV/JSON - Optuna
  in-memory studies leave no .db.

## Round 1 - BOHB-style: TPE + HyperbandPruner (Falkner 2018; Li 2018; Bergstra 2011)
- Space: model variant, threads 1-4, fp16_arith, packing, winograd, sgemm, lightmode, pool allocator, blocktime, cv_threads.
- Fidelity rungs 20 -> 60 -> 150 images; prune on p95. 40 trials, 33 pruned, ~32 min. Found winograd=0, sgemm=0, 4 threads.
- PED-ANOVA (optuna.importance.PedAnovaImportanceEvaluator) for parameter importance when sklearn (fANOVA) is absent.

## Round 2 - constrained MOTPE with warm start (Ozaki 2022; transfer: Li KDD 2022; Salinas 2021)
- Objectives [min J/img, max FPS]; constraints [p95 <= 145 ms, FPS >= 10.3 (margin over the 10 FPS scoring threshold),
  identical predictions, no throttling]. Inject round-1 trials as warm points. Track feasible hypervolume.
- Final race on the best candidates: 2 passes x 300 val images, alternating order to cancel thermal drift; pick by margin
  on the scoring thresholds, then energy. 30 trials, 23 min.

## Round 3 - iterated racing (irace / F-Race)
- Reduced space from rounds 1-2; instances = batches of 25 val images; Friedman test then Nemenyi critical difference to
  eliminate; elites + mutations per iteration. Result in our case: no significant gain -> keep config (that is a valid result).
- Bug to avoid: rejecting runs whose `throttled` list contains the STICKY bit 0x80000 (history since boot).

## Training mini-tune (Optuna TPE, script 13)
- 13 trials x 10 epochs on val: lr0, weight_decay, mosaic, copy_paste, scale, fliplr, flipud, cls. 0.439 -> 0.489 val.
  Winning values (YOLO11n-seg, SGD): lr0 0.0065, wd 0.0006, mosaic 0.55, copy_paste 0.43, scale 0.27, fliplr 0.16,
  flipud 0.05, cls 0.31, then 120 epochs full training.

## Gotchas
- Self-matching `pgrep -f 'ninja|cc1plus'` in wait loops -> use bracket patterns.
- Measurements contaminated by a leftover remote process: check `pgrep -af python` before each trial; reboot.
- Model changes (pruning) are a different tuning axis: see skill `yolo-structured-pruning`.

## Update this skill
See `~/.claude/skills/_maintenance/UPDATE.md`.
