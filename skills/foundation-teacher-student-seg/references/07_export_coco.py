# -*- coding: utf-8 -*-
"""
07_export_coco.py — Export des prédictions au format COCO (masques RLE).

Étapes :
  1. crée le fichier COCO « vérité terrain » du split (par défaut test) à partir des labels
     YOLO-seg : work/data/coco_<split>_gt.json
     - images : id = 1..N (ordre alphabétique des fichiers)
     - catégories : id = indice YOLO + 1 (1 = Cardboar ... 7 = Wood), même ordre que data.yaml
  2. vérifie ce fichier avec pycocotools : la vérité comparée à elle-même doit donner AP = 1.0
  3. prédit avec le modèle et écrit chameleons_predictions.json (liste COCO de résultats :
     image_id, category_id, segmentation RLE, bbox, score) dans le dossier du run
  4. recharge les prédictions avec pycocotools et calcule l'AP masques COCO (contrôle).

Usage :
  python work/scripts/07_export_coco.py work/runs/baseline_s0/weights/best.pt [test|val] [--device cpu]
"""
import argparse
import contextlib
import io
import json
import os

import cv2
import numpy as np
import yaml
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("weights")
ap.add_argument("split", nargs="?", default="test", choices=["val", "test"])
ap.add_argument("--data", default=os.path.join(WORK, "data", "balanced", "data.yaml"))
ap.add_argument("--device", default="0")
ap.add_argument("--conf", type=float, default=0.001)   # seuil bas : utile pour le calcul du mAP
ap.add_argument("--max_det", type=int, default=100)
args = ap.parse_args()

with open(args.data) as f:
    dcfg = yaml.safe_load(f)
NAMES = dcfg["names"]
img_dir = os.path.join(dcfg["path"], dcfg[args.split])
lab_dir = img_dir.replace("images", "labels")
files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))


def rle_of(mask):
    r = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    r["counts"] = r["counts"].decode("ascii")
    return r


# --- 1) Vérité terrain COCO -------------------------------------------------------------
gt = {"info": {"description": "Coastal-FoundationSeg - %s split (team chameleons)" % args.split},
      "images": [], "annotations": [],
      "categories": [{"id": i + 1, "name": n} for i, n in enumerate(NAMES)]}
stem_to_id = {}
ann_id = 1
for img_id, fname in enumerate(files, start=1):
    H, W = cv2.imread(os.path.join(img_dir, fname)).shape[:2]
    stem = os.path.splitext(fname)[0]
    stem_to_id[stem] = img_id
    gt["images"].append({"id": img_id, "file_name": fname, "width": W, "height": H})
    p = os.path.join(lab_dir, stem + ".txt")
    if not os.path.exists(p):
        continue
    for line in open(p):
        v = line.split()
        if not v:
            continue
        pts = np.array([float(x) for x in v[1:]]).reshape(-1, 2) * [W, H]
        mk = np.zeros((H, W), np.uint8)
        cv2.fillPoly(mk, [np.round(pts).astype(np.int32)], 1)
        x, y, w, h = cv2.boundingRect(np.round(pts).astype(np.int32))
        gt["annotations"].append({"id": ann_id, "image_id": img_id, "category_id": int(v[0]) + 1,
                                  "segmentation": [pts.flatten().round(2).tolist()],
                                  "area": float(mk.sum()), "bbox": [x, y, w, h], "iscrowd": 0})
        ann_id += 1
gt_path = os.path.join(WORK, "data", "coco_%s_gt.json" % args.split)
with open(gt_path, "w") as f:
    json.dump(gt, f)
print("Vérité COCO : %s (%d images, %d objets)" % (gt_path, len(gt["images"]), len(gt["annotations"])))


def coco_segm_ap(gt_file, results):
    """AP masques COCO (silencieux). Retourne (AP50-95, AP50)."""
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO(gt_file)
        cd = cg.loadRes(results)
        e = COCOeval(cg, cd, "segm")
        e.evaluate()
        e.accumulate()
        e.summarize()
    return float(e.stats[0]), float(e.stats[1])


# --- 2) Contrôle : la vérité contre elle-même -> 1.0 --------------------------------------
with contextlib.redirect_stdout(io.StringIO()):
    cg = COCO(gt_path)
self_res = []
for a in gt["annotations"]:
    img = cg.imgs[a["image_id"]]
    rles = mask_utils.frPyObjects(a["segmentation"], img["height"], img["width"])
    r = mask_utils.merge(rles)
    r["counts"] = r["counts"].decode("ascii")
    self_res.append({"image_id": a["image_id"], "category_id": a["category_id"],
                     "segmentation": r, "score": 1.0})
self_ap = coco_segm_ap(gt_path, self_res)
print("Contrôle vérité vs elle-même : AP50-95 = %.4f, AP50 = %.4f (attendu 1.0)" % self_ap)

# --- 3) Prédictions ---------------------------------------------------------------------
model = YOLO(args.weights)
preds = []
def predict_by_chunks(**kw):
    """Prédit par paquets de 8 images (une liste entière saturerait les 4 Go du GPU)."""
    for i in range(0, len(files), 8):
        for r in model.predict([os.path.join(img_dir, f) for f in files[i:i + 8]], **kw):
            yield r


for r in predict_by_chunks(stream=True, conf=args.conf,
                       max_det=args.max_det, imgsz=640, retina_masks=True, device=args.device,
                       verbose=False, batch=8):
    if r.masks is None:
        continue
    img_id = stem_to_id[os.path.splitext(os.path.basename(r.path))[0]]
    masks = r.masks.data.cpu().numpy() > 0.5
    for k in range(len(masks)):
        x1, y1, x2, y2 = r.boxes.xyxy[k].tolist()
        preds.append({"image_id": img_id, "category_id": int(r.boxes.cls[k]) + 1,
                      "segmentation": rle_of(masks[k]),
                      "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                      "score": round(float(r.boxes.conf[k]), 5)})
run_dir = os.path.dirname(os.path.dirname(os.path.abspath(args.weights)))
out = os.path.join(run_dir, "chameleons_predictions.json" if args.split == "test"
                   else "chameleons_predictions_%s.json" % args.split)
with open(out, "w") as f:
    json.dump(preds, f)
print("Prédictions : %s (%d masques, %.1f Mo)" % (out, len(preds), os.path.getsize(out) / 1e6))

# --- 4) Rechargement + AP COCO -----------------------------------------------------------
with open(out) as f:
    loaded = json.load(f)
ap_pred = coco_segm_ap(gt_path, loaded) if loaded else (0.0, 0.0)
print("Fichier rechargé avec pycocotools : OK. AP masques COCO = %.4f (AP50 = %.4f)" % ap_pred)
