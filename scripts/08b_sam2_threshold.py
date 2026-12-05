# -*- coding: utf-8 -*-
"""
08b_sam2_threshold.py — Variante « stricte » du raffinement SAM 2, SANS relancer SAM :
on réutilise les masques SAM déjà calculés par 08_sam2_refine.py (dans data/balanced_sam2/train/labels)
et les IoU enregistrées (reports/p3_sam2_iou.csv, même ordre d'objets que les labels).

Règle : on garde le polygone SAM seulement si IoU(SAM, masque humain) >= --iou (défaut 0.85),
sinon on garde le polygone humain d'origine. Val et test : identiques à l'original.
Sortie : data/balanced_sam2_strict/ (images = liens physiques) + reports/p3_sam2_strict_stats.txt
Usage :  python work/scripts/08b_sam2_threshold.py --iou 0.85
"""
import argparse
import collections
import csv
import os
import shutil

import yaml

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--iou", type=float, default=0.85)
ap.add_argument("--name", default="balanced_sam2_strict")
args = ap.parse_args()

ORIG = os.path.join(WORK, "data", "balanced")
SAM = os.path.join(WORK, "data", "balanced_sam2")
DST = os.path.join(WORK, "data", args.name)

# IoU par objet, dans l'ordre des lignes de chaque label
ious = collections.defaultdict(list)
for r in csv.DictReader(open(os.path.join(WORK, "reports", "p3_sam2_iou.csv"))):
    ious[r["image"]].append(float(r["iou_sam_vs_origine"]))

if os.path.exists(DST):
    shutil.rmtree(DST)                     # uniquement notre dossier de sortie
for s in ["train", "val", "test"]:
    os.makedirs(os.path.join(DST, s, "images"))
    os.makedirs(os.path.join(DST, s, "labels"))
    for f in os.listdir(os.path.join(ORIG, s, "images")):
        try:
            os.link(os.path.join(ORIG, s, "images", f), os.path.join(DST, s, "images", f))
        except OSError:
            shutil.copy2(os.path.join(ORIG, s, "images", f), os.path.join(DST, s, "images", f))
    if s != "train":
        for f in os.listdir(os.path.join(ORIG, s, "labels")):
            shutil.copy2(os.path.join(ORIG, s, "labels", f), os.path.join(DST, s, "labels", f))

n_obj = n_sam = 0
per_cls = collections.Counter()
per_cls_sam = collections.Counter()
for f in sorted(os.listdir(os.path.join(ORIG, "train", "labels"))):
    stem = f[:-4]
    o = [l for l in open(os.path.join(ORIG, "train", "labels", f)).read().splitlines() if l.strip()]
    sm = [l for l in open(os.path.join(SAM, "train", "labels", f)).read().splitlines() if l.strip()]
    iou = ious.get(stem, [])
    assert len(o) == len(sm) == len(iou), "désaccord d'objets pour " + stem
    out = []
    for lo, ls, v in zip(o, sm, iou):
        use_sam = v >= args.iou
        out.append(ls if use_sam else lo)
        n_obj += 1
        n_sam += use_sam
        c = int(lo.split()[0])
        per_cls[c] += 1
        per_cls_sam[c] += use_sam
    with open(os.path.join(DST, "train", "labels", f), "w") as g:
        g.write("\n".join(out) + ("\n" if out else ""))

d = yaml.safe_load(open(os.path.join(ORIG, "data.yaml")))
d["path"] = DST
yaml.safe_dump(d, open(os.path.join(DST, "data.yaml"), "w"), sort_keys=False, allow_unicode=True)
names = d["names"]
lines = ["=== SAM 2 strict : masque SAM gardé seulement si IoU >= %.2f ===" % args.iou,
         "Objets du train : %d | remplacés par SAM : %d (%.1f %%) | masques humains gardés : %d"
         % (n_obj, n_sam, 100 * n_sam / n_obj, n_obj - n_sam),
         "Par classe (remplacés / total) :"]
for c in sorted(per_cls):
    lines.append("   %-9s %4d / %4d  (%.1f %%)" % (names[c], per_cls_sam[c], per_cls[c], 100 * per_cls_sam[c] / per_cls[c]))
txt = "\n".join(lines)
print(txt)
open(os.path.join(WORK, "reports", "p3_sam2_strict_stats.txt"), "w").write(txt + "\n")
