# -*- coding: utf-8 -*-
"""
05_train.py — Entraînement YOLO-seg (segmentation d'instances) à partir d'un petit fichier YAML.

Usage :
  python work/scripts/05_train.py work/configs/smoke.yaml
  python work/scripts/05_train.py work/configs/baseline_s0.yaml

Clés du YAML (exemple) :
  name: baseline_s0          # dossier de sortie : work/runs/<name>/
  model: yolo11n-seg.pt
  data: work/data/balanced/data.yaml
  epochs: 40
  imgsz: 640
  batch: 8                   # taille de batch
  batch_fallback: [4, 2]     # si "out of memory" : on réessaie avec ces tailles
  seed: 0
  patience: 15
  device: 0
  workers: 4
  resume: null               # ou chemin vers .../weights/last.pt pour reprendre

Sortie : work/runs/<name>/record.json (hyperparamètres, graine, versions, métriques par
epoch, meilleures métriques, durée) + les fichiers habituels d'Ultralytics (weights/, results.csv...).
"""
import csv
import json
import os
import platform
import sys
import time

import yaml

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(WORK, "runs")

cfg_path = sys.argv[1]
with open(cfg_path) as f:
    cfg = yaml.safe_load(f)

import torch
import ultralytics
from ultralytics import YOLO

name = cfg["name"]
out_dir = os.path.join(RUNS, name)
os.makedirs(out_dir, exist_ok=True)
data = cfg.get("data", os.path.join(WORK, "data", "balanced", "data.yaml"))
if not os.path.isabs(data):
    data = os.path.join(os.path.dirname(WORK), data)

# Arguments passés à Ultralytics (tout ce qui n'est pas une clé "à nous")
OURS = {"name", "model", "data", "batch_fallback", "resume"}
train_args = {k: v for k, v in cfg.items() if k not in OURS}
train_args.update(data=data, project=RUNS, name=name, exist_ok=True)

record = {
    "name": name,
    "config_file": os.path.abspath(cfg_path),
    "config": cfg,
    "versions": {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_torch": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "ultralytics": ultralytics.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2)
        if torch.cuda.is_available() else None,
    },
    "attempts": [],
}


def is_oom(e):
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


t0 = time.time()
batches = [cfg.get("batch", 8)] + list(cfg.get("batch_fallback", []))
used_batch = None
for b in batches:
    t_try = time.time()
    try:
        if cfg.get("resume"):
            # Reprise : Ultralytics relit tous les réglages depuis last.pt
            model = YOLO(cfg["resume"])
            model.train(resume=True)
        else:
            model = YOLO(cfg["model"])
            model.train(**dict(train_args, batch=b))
        used_batch = b
        record["attempts"].append({"batch": b, "ok": True, "seconds": round(time.time() - t_try, 1)})
        break
    except Exception as e:  # on ne rattrape que le manque de mémoire GPU
        record["attempts"].append({"batch": b, "ok": False, "error": str(e)[:300],
                                   "seconds": round(time.time() - t_try, 1)})
        if not is_oom(e) or cfg.get("resume"):
            raise
        print("!!! Mémoire GPU insuffisante avec batch=%d, on réessaie plus petit" % b)
        del model
        torch.cuda.empty_cache()

record["batch_used"] = used_batch
record["duration_s"] = round(time.time() - t0, 1)

# --- Métriques par epoch (results.csv d'Ultralytics) -------------------------------
res_csv = os.path.join(out_dir, "results.csv")
epochs = []
if os.path.exists(res_csv):
    with open(res_csv) as f:
        for r in csv.DictReader(f):
            epochs.append({k.strip(): float(v) for k, v in r.items() if v not in ("", None)})
record["epochs"] = epochs
KEY = "metrics/mAP50-95(M)"   # métrique principale : mAP50-95 des MASQUES
if epochs and KEY in epochs[0]:
    best = max(epochs, key=lambda e: e[KEY])
    record["best"] = best
    record["best_epoch"] = int(best.get("epoch", 0))
if epochs and "time" in epochs[-1]:
    # 'time' = secondes cumulées (entraînement + validation) depuis le début
    record["seconds_per_epoch"] = round(epochs[-1]["time"] / len(epochs), 1)

with open(os.path.join(out_dir, "record.json"), "w") as f:
    json.dump(record, f, indent=2, ensure_ascii=False)
print("record.json écrit :", os.path.join(out_dir, "record.json"))
print("batch utilisé :", used_batch, "| durée totale : %.1f s" % record["duration_s"])
