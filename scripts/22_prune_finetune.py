# -*- coding: utf-8 -*-
"""
22_prune_finetune.py — réentraînement court (récupération) d'un modèle élagué par 21_prune.py.
Le module élagué est gardé tel quel : un entraîneur personnalisé empêche Ultralytics de reconstruire le modèle
depuis le yaml (ce qui annulerait l'élagage). Données : balanced_sam2cp ; hyperparamètres du modèle final (mini-tuning).
Usage : python 22_prune_finetune.py p20 [--epochs 30]
Sortie : runs_prune/<p>/ft/weights/best.pt + record.json (mAP masques VALIDATION, choix ; test calculé à part par 06_eval)
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prune_utils  # noqa: F401  (classes C2fV2/C3k2V2 nécessaires au chargement)
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.segment import SegmentationTrainer

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("p")
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--device", default="0")
ap.add_argument("--fraction", type=float, default=1.0)
ap.add_argument("--name", default="ft")
ap.add_argument("--init", default="pruned.pt", help="point de départ (ex. ft/weights/best.pt pour prolonger)")
ap.add_argument("--lr0", type=float, default=0.006493)
ap.add_argument("--warmup", type=float, default=1)
ap.add_argument("--close_mosaic", type=int, default=5)
a = ap.parse_args()
d = os.path.join(WORK, "runs_prune", a.p)


class PrunedTrainer(SegmentationTrainer):
    """Renvoie le module élagué au lieu d'un modèle reconstruit depuis le yaml."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        assert isinstance(weights, torch.nn.Module), "le modèle élagué doit être passé tel quel"
        m = weights.float()
        for p in m.parameters():
            p.requires_grad_(True)
        return m


y = YOLO(os.path.join(d, a.init))
hp = dict(lr0=a.lr0, weight_decay=0.000597, mosaic=0.55245, copy_paste=0.425671, scale=0.27084, fliplr=0.159034,
          flipud=0.053088, cls=0.308304, optimizer="SGD")
t = time.time()
y.train(trainer=PrunedTrainer, data=os.path.join(WORK, "data", "balanced_sam2cp", "data.yaml"), epochs=a.epochs, imgsz=640,
        batch=a.batch, device=a.device, workers=4, seed=0, fraction=a.fraction, patience=a.epochs, close_mosaic=a.close_mosaic, warmup_epochs=a.warmup, project=d, name=a.name,
        exist_ok=True, plots=True, amp=True, **hp)
best = os.path.join(d, a.name, "weights", "best.pt")
yv = YOLO(best)
r = yv.val(data=os.path.join(WORK, "data", "balanced", "data.yaml"), split="val", imgsz=640, batch=8, device=a.device, plots=False,
           project=d, name=a.name + "_val", exist_ok=True, verbose=False)
rec = {"p": a.p, "init": a.init, "epochs": a.epochs, "hyperparametres": hp, "duree_s": round(time.time() - t),
       "val_mask_mAP50_95": float(r.seg.map), "val_mask_mAP50": float(r.seg.map50), "val_box_mAP50_95": float(r.box.map),
       "stats_elagage": json.load(open(os.path.join(d, "stats.json")))}
json.dump(rec, open(os.path.join(d, "record_%s.json" % a.name), "w"), indent=1)
print(json.dumps(rec, ensure_ascii=False))
