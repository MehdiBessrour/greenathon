# -*- coding: utf-8 -*-
"""
08_sam2_refine.py — P3 méthode 1 : raffinement des masques du TRAIN avec SAM 2 (« professeur »).

Pour chaque image du train équilibré (work/data/balanced/train) :
  - pour chaque objet annoté, on calcule sa boîte englobante à partir de son polygone ;
  - on donne cette boîte à SAM 2 (sam2.1_t.pt) qui propose un masque plus précis ;
  - on transforme le masque SAM en polygone (plus grand contour) ;
  - on GARDE le polygone SAM seulement si son IoU avec le polygone d'origine est >= 0.5,
    sinon on garde le polygone d'origine (SAM s'est probablement trompé d'objet).
La classe de l'objet ne change jamais. Les polygones restent des polygones.

Sortie : NOUVEAU dataset work/data/balanced_sam2/ (le dataset d'origine n'est pas modifié)
  train : labels raffinés ; val et test : labels d'origine (identiques)
  les images sont des liens physiques (hardlinks) vers celles de balanced/ (pas de place en plus)
Rapports : work/reports/p3_sam2_stats.txt, p3_sam2_iou.csv,
           p3_sam2_grid_1_random.jpg, p3_sam2_grid_2_most_changed.jpg

Usage :  python work/scripts/08_sam2_refine.py [--device 0|cpu] [--limit N]
"""
import argparse
import csv
import os
import random
import shutil

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw
from ultralytics import SAM

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(WORK, "data", "balanced")
DST = os.path.join(WORK, "data", "balanced_sam2")
IOU_KEEP = 0.5

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="0")
ap.add_argument("--limit", type=int, default=0, help="test rapide : nombre d'images max")
ap.add_argument("--weights", default=os.path.join(WORK, "weights", "sam2.1_t.pt"))
args = ap.parse_args()

with open(os.path.join(SRC, "data.yaml")) as f:
    dcfg = yaml.safe_load(f)
NAMES = dcfg["names"]


def link_or_copy(a, b):
    try:
        os.link(a, b)
    except OSError:
        shutil.copy2(a, b)


# --- Préparation du nouveau dataset (val / test identiques) ---------------------------
if os.path.exists(DST):
    shutil.rmtree(DST)   # on ne supprime QUE notre dossier de sortie
for s in ["train", "val", "test"]:
    os.makedirs(os.path.join(DST, s, "images"))
    os.makedirs(os.path.join(DST, s, "labels"))
    for f in os.listdir(os.path.join(SRC, s, "images")):
        link_or_copy(os.path.join(SRC, s, "images", f), os.path.join(DST, s, "images", f))
    if s != "train":
        for f in os.listdir(os.path.join(SRC, s, "labels")):
            shutil.copy2(os.path.join(SRC, s, "labels", f), os.path.join(DST, s, "labels", f))
dcfg2 = dict(dcfg, path=DST)
with open(os.path.join(DST, "data.yaml"), "w") as f:
    yaml.safe_dump(dcfg2, f, sort_keys=False, allow_unicode=True)

# --- Raffinement du train -------------------------------------------------------------
model = SAM(args.weights)
train_imgs = sorted(os.listdir(os.path.join(SRC, "train", "images")))
if args.limit:
    train_imgs = train_imgs[:args.limit]
rows = []                 # une ligne par objet : image, classe, iou, gardé
examples = []             # pour les planches : (stem, idx objet, iou)
n_imgs_changed = 0
for n, fname in enumerate(train_imgs):
    stem = os.path.splitext(fname)[0]
    img_path = os.path.join(SRC, "train", "images", fname)
    lab_src = os.path.join(SRC, "train", "labels", stem + ".txt")
    objs = []
    for line in open(lab_src):
        v = line.split()
        if v:
            objs.append((int(v[0]), np.array([float(x) for x in v[1:]]).reshape(-1, 2)))
    out_lines = []
    if objs:
        H, W = cv2.imread(img_path).shape[:2]
        boxes, gt_masks = [], []
        for c, pts in objs:
            p = pts * [W, H]
            boxes.append([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()])
            mk = np.zeros((H, W), np.uint8)
            cv2.fillPoly(mk, [np.round(p).astype(np.int32)], 1)
            gt_masks.append(mk)
        res = model(img_path, bboxes=boxes, device=args.device, verbose=False)[0]
        sam_masks = res.masks.data.cpu().numpy() > 0.5 if res.masks is not None else []
        changed = False
        for k, (c, pts) in enumerate(objs):
            new_pts, iou = None, 0.0
            if k < len(sam_masks):
                m8 = sam_masks[k].astype(np.uint8)
                cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    cnt = max(cnts, key=cv2.contourArea)
                    cnt = cv2.approxPolyDP(cnt, 1.0, True).reshape(-1, 2)
                    if len(cnt) >= 3:
                        poly = np.zeros((H, W), np.uint8)
                        cv2.fillPoly(poly, [cnt.astype(np.int32)], 1)
                        g = gt_masks[k].astype(bool)
                        q = poly.astype(bool)
                        iou = float((g & q).sum() / max(1, (g | q).sum()))
                        new_pts = cnt / [W, H]
            keep_sam = new_pts is not None and iou >= IOU_KEEP
            rows.append([stem, NAMES[c], round(iou, 4), int(keep_sam)])
            if keep_sam:
                changed = True
                examples.append((stem, k, iou))
            use = new_pts if keep_sam else pts
            out_lines.append("%d %s" % (c, " ".join("%.6f" % min(1, max(0, v)) for v in use.flatten())))
        n_imgs_changed += changed
    with open(os.path.join(DST, "train", "labels", stem + ".txt"), "w") as f:
        f.write("\n".join(out_lines) + ("\n" if out_lines else ""))
    if (n + 1) % 200 == 0:
        print("%d / %d images" % (n + 1, len(train_imgs)), flush=True)

# --- Statistiques ----------------------------------------------------------------------
with open(os.path.join(WORK, "reports", "p3_sam2_iou.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image", "classe", "iou_sam_vs_origine", "masque_sam_garde"])
    w.writerows(rows)
ious = np.array([r[2] for r in rows])
kept = np.array([r[3] for r in rows]).astype(bool)
lines = ["=== SAM 2 (sam2.1_t) : raffinement des masques du train ===",
         "Images traitées : %d | images avec au moins un masque remplacé : %d" % (len(train_imgs), n_imgs_changed),
         "Objets : %d | remplacés par SAM (IoU >= %.1f) : %d (%.1f %%) | gardés d'origine : %d"
         % (len(rows), IOU_KEEP, kept.sum(), 100 * kept.mean(), (~kept).sum()),
         "IoU SAM vs origine : moyenne %.3f | médiane %.3f | p10 %.3f | p90 %.3f"
         % (ious.mean(), np.median(ious), np.percentile(ious, 10), np.percentile(ious, 90)),
         "Répartition des IoU :"]
for a, b in [(0, .3), (.3, .5), (.5, .7), (.7, .8), (.8, .9), (.9, 1.01)]:
    lines.append("   [%.1f - %.1f[ : %d" % (a, min(b, 1), ((ious >= a) & (ious < b)).sum()))
lines.append("Par classe (remplacés / total, IoU médiane) :")
for c in NAMES:
    sel = np.array([r[1] == c for r in rows])
    if sel.any():
        lines.append("   %-9s %4d / %4d   %.3f" % (c, kept[sel].sum(), sel.sum(), np.median(ious[sel])))
txt = "\n".join(lines)
print(txt)
with open(os.path.join(WORK, "reports", "p3_sam2_stats.txt"), "w") as f:
    f.write(txt + "\n")


# --- Planches visuelles : origine (gauche) vs SAM 2 (droite) ---------------------------------
def draw(stem, labdir, title):
    im = Image.open(os.path.join(SRC, "train", "images", stem + ".jpg")).convert("RGB")
    W, H = im.size
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    for line in open(os.path.join(labdir, stem + ".txt")):
        v = line.split()
        if v:
            pts = [(float(v[i]) * W, float(v[i + 1]) * H) for i in range(1, len(v) - 1, 2)]
            d.polygon(pts, fill=(0, 255, 80, 80), outline=(255, 0, 0, 255), width=2)
    im = Image.alpha_composite(im.convert("RGBA"), over).convert("RGB").resize((400, 400))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 386, 400, 400], fill=(0, 0, 0))
    d.text((3, 387), title[:64], fill=(255, 255, 255))
    return im


def grid(stems_titles, path):
    g = Image.new("RGB", (4 * 404, 4 * 404), (255, 255, 255))
    i = 0
    for stem, t in stems_titles[:8]:
        for labdir, side in [(os.path.join(SRC, "train", "labels"), "ORIGINE "),
                             (os.path.join(DST, "train", "labels"), "SAM2 ")]:
            g.paste(draw(stem, labdir, side + t), ((i % 4) * 404, (i // 4) * 404))
            i += 1
    g.save(path, quality=90)
    print("écrit :", path)


rnd = random.Random(42)
by_img = {}
for stem, k, iou in examples:
    by_img.setdefault(stem, []).append(iou)
stems = sorted(by_img)
if stems:
    pick = rnd.sample(stems, min(8, len(stems)))
    grid([(s, "IoU min %.2f" % min(by_img[s])) for s in pick],
         os.path.join(WORK, "reports", "p3_sam2_grid_1_random.jpg"))
    most = sorted(stems, key=lambda s: min(by_img[s]))[:8]
    grid([(s, "IoU min %.2f" % min(by_img[s])) for s in most],
         os.path.join(WORK, "reports", "p3_sam2_grid_2_most_changed.jpg"))
