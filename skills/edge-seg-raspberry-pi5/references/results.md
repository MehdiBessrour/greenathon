# Measured results (GREENATHON 1.0, Raspberry Pi 5 8 GB, 640x640, 4 threads)

| Step | FPS | p95 ms | J/img | Note |
|---|---|---|---|---|
| Start: NCNN FP16, full-image masks | 4.7 | 245 | 0.58 | |
| Fast masks (in box) | 6.3 | 169 | 0.54 | slowed by leftover process |
| Tuner round 1 config | 8.1 | 135 | 0.50 | slowed by leftover process |
| After reboot, YOLO26n | 10.74 | 96 | 0.46 | |
| Final full YOLO11n (sam2cp) | 10.60 | 97 | 0.47 | |
| **Pruned p20 (official)** | **11.06** | **101.6** | 0.41-0.46 | 10/10 jury score |

Formats (agent n8n campaign, 30 val images): NCNN FP16 10.4 FPS; NCNN FP32 4.1; ONNX FP32 4.9; ONNX INT8 5.4; YOLO26n INT8 7.9.
Scoring (single-board computer): FPS >= 10 -> 6 pts, 5-10 -> 4, 2-5 -> 2; p95 < 150 ms -> 4, 150-500 -> 2, > 500 -> 1.
