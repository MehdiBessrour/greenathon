---
name: edge-seg-raspberry-pi5
description: Deploy and benchmark an instance-segmentation model (YOLO-seg) on a Raspberry Pi 5 (CPU only) with NCNN FP16 - export, fast mask post-processing, honest end-to-end latency/FPS/energy measurement (PMIC), thermal/throttling handling, one-command jury benchmark, live web demo. Use when deploying vision models on Pi 5 / ARM boards, measuring FPS/p50/p95/J per image, or preparing an embedded evaluation in front of a jury.
version: 1.0.0
updated: 2026-12-06
source_project: GREENATHON 1.0 Coastal-FoundationSeg (team chameleons) - /home/raki/Desktop/grenathon1.0
---

# Edge segmentation on Raspberry Pi 5

Proven recipe (measured, GREENATHON 1.0): YOLO11n-seg 640x640 on Pi 5 8 GB, 4 cores, no overclock ->
**11.06 FPS, p95 101.6 ms end-to-end, 0.41-0.46 J/image, 77 degC, 107 MB RAM, 4.4 MB model (NCNN FP16, 20 % pruned)**.
Start point was 4.7 FPS / p95 245 ms. See `references/results.md` for the full progression.

## 1. Export (on the PC)
- `YOLO(pt).export(format="ncnn", half=True, imgsz=640)` -> folder `*_ncnn_model` (param+bin). Ultralytics loads NCNN dirs
  only if the folder name ends in `_ncnn_model` (rename when evaluating).
- Installing `pnnx` with uv/pip can try to replace torch with another CUDA build: install `ncnn`/`pnnx` with `--no-deps`, pin torch.
- Check accuracy of the exported format on VALIDATION with the same protocol for every format (batch=1). FP16 NCNN kept mAP
  (0.4829 vs 0.4805 PyTorch). ONNX Runtime INT8 (dynamic) lost ~0.002 mAP and was SLOWER on the Pi (5.4 vs 10.4 FPS) -> rejected.
  ncnn2int8 needed downloaded binaries; not worth it for nano models.

## 2. Inference code on the Pi (python `ncnn` binding)
- Options that won: `use_fp16_arithmetic=1, use_packing_layout=1, use_winograd_convolution=0, use_sgemm_convolution=0,
  lightmode=1, 4 threads, blocktime 20`. Keep these in a frozen `pi_tuner_best.yaml` read by every tool.
- Keep PoolAllocator objects as globals (otherwise segfault). `use_local_pool_allocator` may not exist in the binding: `hasattr` guard.
- **Fast masks**: compute each mask only inside its box (crop proto, upsample crop) instead of full 640x640 -> pixel-identical
  output, p95 245 -> 169 ms. Biggest single win before tuning.
- Measure END-TO-END latency (read + network + NMS + masks) with warm-up frames excluded; report p50, p95, FPS, network-only p50.

## 3. Measurement protocol (what juries accept)
- Script `jury.sh` (template in `references/jury_sh_template.md`): preflight (no other python bench/live/tuner, Chromium closed,
  CPU idle < 15 % over 3 s via /proc/stat, temp < 65 degC wait up to 60 s), stop live demo, 20 s idle power baseline,
  20 warm-up images, 300 test images, prints table + score.
- Energy: Pi 5 PMIC (`vcgencmd pmic_read_adc`) total minus idle = net W; J/image = net W / FPS. SAY it is PMIC, not a USB meter.
- `vcgencmd get_throttled`: `0x80000` = 80 degC soft limit reached SINCE BOOT (sticky history, not current). Current throttling =
  bits 0x4/0x8/0x2. Do not reject runs on the sticky bit. Reboot before the official run -> shows 0x0.
- One measurement at a time. A process started over SSH can survive the SSH disconnect and silently eat 3 cores
  (our 20:47-01:40 measurements were all slowed ~25 %). Always `pgrep -af python` before measuring; reboot when in doubt.
- Fan (Active Cooler) mandatory; sustained runs reach 78-81 degC.

## 4. Live demo / monitoring (see references/live_demo.md)
- `live_server.py` (stdlib http.server): tiles FPS/p50/p95/net/W/J/temp/throttled/CPU/RAM/detections + 4 charts, last frame.
- Single-inference rule: demo, simulation ("Live Monitor") and jury measurement exclude each other (lock file
  `/tmp/grn_simulation.lock`, visible-tab-only claim, jury button that stops demo, runs jury.sh detached with `setsid`,
  writes `jury_result.json`, restarts demo).
- Video simulation: decode all frames in RAM once (seeking an MP4 per frame cost ~30 ms PC / ~100 ms Pi: 4.6 -> 10 FPS);
  pre-encode static raw JPEGs; draw masks + JPEG in a separate thread.

## 5. Remote control pitfalls
- `pkill -f pattern` / `pgrep -f pattern` match your own shell command: use `[l]ive_server.py` bracket trick or explicit PIDs.
- Starting a background server over SSH: `ssh -f ... 'setsid nohup cmd > log 2>&1 < /dev/null &' >/dev/null 2>&1 </dev/null`
  otherwise the SSH session (and any pipe on the PC) hangs.
- Use systemd-run --user units for long PC jobs (survive session restarts).

## Update this skill
Follow `~/.claude/skills/_maintenance/UPDATE.md`: bump `version`/`updated`, add a line to `CHANGELOG.md`, keep numbers only if measured.
