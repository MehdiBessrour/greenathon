# -*- coding: utf-8 -*-
"""
04_check_masks.py — Vérification visuelle des masques (polygones) sur les images.

Crée 3 planches de 16 vignettes avec les masques colorés et le nom de la classe :
  p1_mask_check_1_train.jpg   16 images train originales tirées au hasard
  p1_mask_check_2_augment.jpg 8 paires (source | copie augmentée) : vérifie que les
                              flips / rotations gardent les masques bien alignés
  p1_mask_check_3_valtest.jpg 16 images val / test tirées au hasard
Lancer :  python work/scripts/04_check_masks.py
"""
import csv
import os
import random

import yaml
from PIL import Image, ImageDraw

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(WORK, "data", "balanced")
OUT = os.path.join(WORK, "reports")
TILE = 400
rnd = random.Random(42)

with open(os.path.join(DATA, "data.yaml")) as f:
    NAMES = yaml.safe_load(f)["names"]
COLORS = [(255, 140, 0), (255, 0, 200), (0, 200, 255), (255, 40, 40), (255, 255, 0), (0, 255, 80), (150, 75, 0)]


def draw(split, stem, title=""):
    """Image + masques semi-transparents + contour + nom de classe."""
    im = Image.open(os.path.join(DATA, split, "images", stem + ".jpg")).convert("RGB")
    W, H = im.size
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    labels = []
    with open(os.path.join(DATA, split, "labels", stem + ".txt")) as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            c = int(p[0])
            pts = [(float(p[i]) * W, float(p[i + 1]) * H) for i in range(1, len(p) - 1, 2)]
            d.polygon(pts, fill=COLORS[c] + (90,), outline=COLORS[c] + (255,), width=3)
            labels.append((c, min(pts, key=lambda q: q[1])))
    im = Image.alpha_composite(im.convert("RGBA"), over).convert("RGB")
    im = im.resize((TILE, TILE))
    d = ImageDraw.Draw(im)
    for c, (x, y) in labels:
        x, y = x * TILE / W, max(0, y * TILE / H - 12)
        d.rectangle([x, y, x + 7 * len(NAMES[c]), y + 11], fill=(0, 0, 0))
        d.text((x + 1, y), NAMES[c], fill=COLORS[c])
    d.rectangle([0, TILE - 14, TILE, TILE], fill=(0, 0, 0))
    d.text((3, TILE - 13), (title or stem)[:64], fill=(255, 255, 255))
    return im


def grid(tiles, path):
    g = Image.new("RGB", (4 * TILE + 3 * 4, 4 * TILE + 3 * 4), (255, 255, 255))
    for i, t in enumerate(tiles[:16]):
        g.paste(t, ((i % 4) * (TILE + 4), (i // 4) * (TILE + 4)))
    g.save(path, quality=90)
    print("écrit :", path)


def stems(split):
    return sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(DATA, split, "images")))


# 1) train originaux (on prend des images avec au moins un objet)
train_orig = [s for s in stems("train") if "__aug_" not in s
              and os.path.getsize(os.path.join(DATA, "train", "labels", s + ".txt")) > 0]
grid([draw("train", s) for s in rnd.sample(train_orig, 16)], os.path.join(OUT, "p1_mask_check_1_train.jpg"))

# 2) paires source | copie augmentée
with open(os.path.join(DATA, "train_copies.csv")) as f:
    copies = list(csv.DictReader(f))
tiles = []
for c in rnd.sample(copies, 8):
    tiles.append(draw("train", c["source"], "SOURCE " + c["source"][:40]))
    tiles.append(draw("train", c["copie"], "COPIE " + c["transformation"]))
grid(tiles, os.path.join(OUT, "p1_mask_check_2_augment.jpg"))

# 3) val + test
vt = [("val", s) for s in rnd.sample(stems("val"), 8)] + [("test", s) for s in rnd.sample(stems("test"), 8)]
grid([draw(sp, s, sp.upper() + " " + s[:40]) for sp, s in vt], os.path.join(OUT, "p1_mask_check_3_valtest.jpg"))
