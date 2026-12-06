# -*- coding: utf-8 -*-
"""
06_eval.py — Évaluation d'un modèle YOLO-seg sur val ou test (work/data/balanced).

Calcule :
  1. mAP50-95 et mAP50 des MASQUES (validation Ultralytics), globaux et par classe ;
  2. mIoU sémantique : on dessine les masques vérité terrain et les masques prédits
     (confiance >= 0.25) dans une carte de classes, puis IoU par classe et moyenne ;
  3. règle « petits déchets » : les 7 classes fusionnées en une seule classe « déchet »,
     petit objet = masque vérité < 1024 px², prédictions à conf >= 0.25,
     une prédiction trouve un objet si IoU des masques >= 0.5 ;
     -> rappel sur les petits objets, et fausses alarmes (prédictions qui ne touchent
        aucun objet, toutes tailles confondues).

Usage :
  python work/scripts/06_eval.py work/runs/baseline_s0/weights/best.pt val
  python work/scripts/06_eval.py work/runs/baseline_s0/weights/best.pt test [--device cpu]

Sorties (dans le dossier du run, ex. work/runs/baseline_s0/) :
  record.json  -> clé "eval" -> "<split>"
  eval_<split>.csv   une ligne par classe + ligne "all"
"""
import argparse
import csv
import json
import os
import time

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONF = 0.25          # seuil de confiance pour mIoU et règle petits déchets
SMALL = 1024         # petit objet = aire du masque < 1024 px² (32 x 32)
IOU_MATCH = 0.5

ap = argparse.ArgumentParser()
ap.add_argument("weights")
ap.add_argument("split", choices=["val", "test"])
ap.add_argument("--data", default=os.path.join(WORK, "data", "balanced", "data.yaml"))
ap.add_argument("--device", default="0")
ap.add_argument("--batch", type=int, default=8)
args = ap.parse_args()

weights = os.path.abspath(args.weights)
run_dir = os.path.dirname(os.path.dirname(weights))       # .../runs/<nom>/
with open(args.data) as f:
    dcfg = yaml.safe_load(f)
NAMES = dcfg["names"]
NC = len(NAMES)
img_dir = os.path.join(dcfg["path"], dcfg[args.split])
lab_dir = img_dir.replace("images", "labels")
t0 = time.time()
model = YOLO(weights)

# --- 1) mAP masques (Ultralytics) ---------------------------------------------------
m = model.val(data=args.data, split=args.split, imgsz=640, batch=args.batch, device=args.device,
              plots=False, verbose=False, project=run_dir, name="eval_" + args.split, exist_ok=True)
seg = m.seg
per_class = {}
for i, c in enumerate(m.ap_class_index):
    per_class[NAMES[int(c)]] = {"mask_mAP50_95": float(seg.ap[i]), "mask_mAP50": float(seg.ap50[i])}
result = {"weights": weights, "split": args.split,
          "mask_mAP50_95": float(seg.map), "mask_mAP50": float(seg.map50),
          "box_mAP50_95": float(m.box.map), "box_mAP50": float(m.box.map50)}


# --- Outils ----------------------------------------------------------------------------
def gt_masks(stem, W, H):
    """Liste (classe, masque booléen HxW) depuis le label YOLO-seg."""
    out = []
    p = os.path.join(lab_dir, stem + ".txt")
    if os.path.exists(p):
        with open(p) as f:
            for line in f:
                v = line.split()
                if not v:
                    continue
                pts = np.array([float(x) for x in v[1:]], dtype=np.float32).reshape(-1, 2)
                pts = np.round(pts * [W, H]).astype(np.int32)
                mk = np.zeros((H, W), np.uint8)
                cv2.fillPoly(mk, [pts], 1)
                out.append((int(v[0]), mk.astype(bool)))
    return out


def iou_matrix(a, b):
    """IoU entre deux piles de masques (N,H,W) et (M,H,W)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    A = a.reshape(len(a), -1).astype(np.float32)
    B = b.reshape(len(b), -1).astype(np.float32)   # (piles non vides ici)
    inter = A @ B.T
    union = A.sum(1)[:, None] + B.sum(1)[None, :] - inter
    return inter / np.maximum(union, 1)


# --- 2) et 3) : prédictions à conf 0.25 ---------------------------------------------
inter = np.zeros(NC + 1)       # index NC = fond
union = np.zeros(NC + 1)
n_small = n_small_found = 0
n_gt = n_gt_found = 0
n_pred = n_false = 0
files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
def predict_by_chunks(**kw):
    """Prédit par paquets de 8 images (une liste entière saturerait les 4 Go du GPU)."""
    for i in range(0, len(files), 8):
        for r in model.predict([os.path.join(img_dir, f) for f in files[i:i + 8]], **kw):
            yield r


for r in predict_by_chunks(stream=True, conf=CONF, imgsz=640,
                       retina_masks=True, device=args.device, verbose=False, batch=args.batch):
    H, W = r.orig_shape
    stem = os.path.splitext(os.path.basename(r.path))[0]
    gts = gt_masks(stem, W, H)
    if r.masks is not None and len(r.masks):
        pm = r.masks.data.cpu().numpy() > 0.5
        pc = r.boxes.cls.cpu().numpy().astype(int)
        ps = r.boxes.conf.cpu().numpy()
    else:
        pm, pc, ps = np.zeros((0, H, W), bool), np.zeros(0, int), np.zeros(0)

    # Cartes sémantiques (fond = NC). Prédictions peintes de la plus faible à la plus forte confiance.
    gsem = np.full((H, W), NC, np.int16)
    for c, mk in gts:
        gsem[mk] = c
    psem = np.full((H, W), NC, np.int16)
    for k in np.argsort(ps):
        psem[pm[k]] = pc[k]
    for c in range(NC + 1):
        g, p = gsem == c, psem == c
        inter[c] += np.logical_and(g, p).sum()
        union[c] += np.logical_or(g, p).sum()

    # Règle « petits déchets » : une seule classe, appariement glouton par confiance
    gm = np.array([mk for _, mk in gts]) if gts else np.zeros((0, H, W), bool)
    areas = gm.reshape(len(gm), H * W).sum(1)
    iou = iou_matrix(gm, pm)
    found = np.zeros(len(gm), bool)
    for k in np.argsort(-ps):
        if len(gm) == 0:
            n_false += 1
            continue
        cand = np.where(~found & (iou[:, k] >= IOU_MATCH))[0]
        if len(cand):
            found[cand[np.argmax(iou[cand, k])]] = True
        else:
            n_false += 1
    n_pred += len(ps)
    n_gt += len(gm)
    n_gt_found += int(found.sum())
    small = areas < SMALL
    n_small += int(small.sum())
    n_small_found += int((found & small).sum())

ious = inter / np.maximum(union, 1)
for i, n in enumerate(NAMES):
    per_class.setdefault(n, {})["IoU"] = float(ious[i])
result.update({
    "mIoU": float(ious[:NC].mean()), "IoU_background": float(ious[NC]),
    "per_class": per_class,
    "small_litter": {"conf": CONF, "area_max_px2": SMALL, "iou_match": IOU_MATCH,
                     "n_small_gt": n_small, "small_found": n_small_found,
                     "small_recall": n_small_found / n_small if n_small else None,
                     "n_gt_all": n_gt, "recall_all": n_gt_found / n_gt if n_gt else None,
                     "n_pred": n_pred, "false_alarms": n_false,
                     "false_alarms_per_image": n_false / len(files),
                     "n_images": len(files)},
    "seconds": round(time.time() - t0, 1),
})

# --- Écriture ---------------------------------------------------------------------------
rec_path = os.path.join(run_dir, "record.json")
rec = json.load(open(rec_path)) if os.path.exists(rec_path) else {}
rec.setdefault("eval", {})[args.split] = result
with open(rec_path, "w") as f:
    json.dump(rec, f, indent=2, ensure_ascii=False)
with open(os.path.join(run_dir, "eval_%s.csv" % args.split), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["classe", "mask_mAP50_95", "mask_mAP50", "IoU"])
    for n in NAMES:
        d = per_class.get(n, {})
        w.writerow([n, "%.4f" % d.get("mask_mAP50_95", 0), "%.4f" % d.get("mask_mAP50", 0), "%.4f" % d.get("IoU", 0)])
    w.writerow(["all", "%.4f" % result["mask_mAP50_95"], "%.4f" % result["mask_mAP50"], "%.4f" % result["mIoU"]])

s = result["small_litter"]
print("\n=== %s | %s ===" % (os.path.basename(run_dir), args.split))
print("masques mAP50-95 = %.4f | mAP50 = %.4f | mIoU = %.4f" % (result["mask_mAP50_95"], result["mask_mAP50"], result["mIoU"]))
for n in NAMES:
    d = per_class[n]
    print("  %-9s mAP50-95 %.3f  mAP50 %.3f  IoU %.3f" % (n, d.get("mask_mAP50_95", 0), d.get("mask_mAP50", 0), d["IoU"]))
print("Petits déchets (<%d px²) : rappel %d/%d = %s | fausses alarmes %d (%.2f / image) sur %d prédictions"
      % (SMALL, s["small_found"], s["n_small_gt"],
         "%.3f" % s["small_recall"] if s["small_recall"] is not None else "n/a",
         s["false_alarms"], s["false_alarms_per_image"], s["n_pred"]))
