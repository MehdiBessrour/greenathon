---
name: yolo-structured-pruning
description: Structured channel pruning of Ultralytics YOLO11/YOLOv8 segmentation models with Torch-Pruning (DepGraph), including the C2f/C3k2 split fix, sensitivity analysis, hardware-aware channel rounding (multiples of 8 for NCNN FP16), recovery fine-tuning without Ultralytics rebuilding the model from yaml, NCNN export of the pruned model, and on-device acceptance criteria. Use when shrinking a YOLO model for an edge device or when the user mentions pruning / élagage.
version: 1.0.0
updated: 2026-12-06
source_project: GREENATHON 1.0 - scripts 21_prune.py, 22_prune_finetune.py, 23_prune_race.py, prune_utils.py
---

# Structured pruning of YOLO-seg (Torch-Pruning / DepGraph, Fang CVPR 2023)

Measured result (YOLO11n-seg, 7 classes): 20 % ratio -> 10.36 -> 9.00 GFLOPs, 2.86 -> 2.12 M params, NCNN 5.6 -> 4.4 MB,
Pi 5 network p50 86.4 -> 81.6 ms, 10.56 -> 11.07 FPS, 0.475 -> 0.419 J/img; after 60-epoch recovery val 0.5425 (full 0.5445),
but NCNN val 0.5515 -> 0.5370 and test 0.5244 -> 0.5059 (declare it). Found MORE small objects (23/37 vs 21/37).

## Recipe
1. **Convert C2f/C3k2 before pruning**: their `cv1(x).chunk(2)` confuses DepGraph (IndexError). Replace `cv1` by two convs
   `cv0`, `cv1b` (split weights + BN stats), set `mod.__class__` to subclasses defined in an importable module
   (`prune_utils.py` with `forward` AND `forward_split` overridden). Call `model.eval()` AFTER the swap (new BN default to train
   mode -> wrong outputs). Check max abs diff ~1e-4.
2. **Ignore**: the whole Segment head (proto + detection), C2PSA attention, and the first layers found fragile by a
   one-layer-at-a-time sensitivity test (layers 0-3 here: pruning layer 2 alone by 10 % dropped max class score 0.93 -> 0.10).
3. `tp.pruner.BasePruner(model, example, importance=tp.importance.GroupMagnitudeImportance(p=2), pruning_ratio=r,
   ignored_layers=..., round_to=8)`. **round_to=8 matters**: with 4, the Pi was NOT faster (NCNN FP16 packs channels by 8).
4. Without fine-tuning mAP collapses to ~0 even at 10 % (normal for nano models); BN recalibration helps only a little.
5. **Save** `{"model": module.half()}` with torch.save; load with `import prune_utils` first.
6. **Fine-tune** with a custom `SegmentationTrainer` whose `get_model()` returns the passed module (Ultralytics otherwise
   rebuilds from yaml and silently un-prunes). Same data + tuned hyperparams. 30 epochs -> 0.5375; restarting from best with
   lower lr -> worse (0.524: optimizer/EMA reset); **one 60-epoch schedule from the pruned model -> 0.5425** (best).
7. Export NCNN from the pruned .pt (needs `forward_split` override). Measure speed on device BEFORE fine-tuning (speed does
   not depend on weight values; compare network-only latency since detections affect NMS time).
8. Acceptance (decide on VALIDATION, in the DEPLOYED format too): mAP >= ref - 0.005, FPS/p95 constraints, better energy or
   temperature. Check NCNN-format accuracy with the same protocol for both models before switching.

## Related
Nechypurenko 2026 (hardware-aware pruning, YOLOv8n 30 % channels -> -38.55 % latency), Sabaghian 2026 (YOLOv8 pruning +
channel-wise distillation for aerial edge). Next step not done: distill the full model into the pruned one.

## Update this skill
See `~/.claude/skills/_maintenance/UPDATE.md`.
