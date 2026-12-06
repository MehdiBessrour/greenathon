# -*- coding: utf-8 -*-
"""
15_sam2_copypaste.py — P3 méthode 2 : copier-coller d'objets découpés par SAM 2 pour les classes faibles.

  - classes ciblées : les 3 classes au plus faible AP val de la baseline (moyenne des 3 graines) ;
  - objets sources : TRAIN uniquement (images originales, pas les copies augmentées), et seulement les objets
    dont le masque SAM 2 colle très bien au masque humain (IoU >= 0.85) -> découpes propres ;
  - on découpe exactement les pixels du masque SAM et on les colle sur d'AUTRES images du train :
    position au hasard avec moins de 10 % de recouvrement avec les objets déjà annotés,
    échelle 0.7-1.3, miroir horizontal au hasard, bord légèrement adouci (feather) ;
  - le nouveau polygone = le masque SAM collé (exact pour l'objet collé) ;
  - les masques humains de tous les objets d'origine restent inchangés ; val et test identiques.
  - budget par classe : max(médiane - compte, 30 % du compte)  (les 3 classes faibles sont déjà proches
    ou au-dessus de la médiane après équilibrage : on ajoute surtout de la DIVERSITÉ de contexte).
Sorties : data/balanced_sam2cp/ ; reports/p3_sam2cp_stats.csv ; reports/p3_sam2cp_examples.jpg
Usage :  python work/scripts/15_sam2_copypaste.py
"""
import collections
import csv
import json
import os
import random
import shutil
import statistics

import cv2
import numpy as np
import yaml

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORIG = os.path.join(WORK, "data", "balanced")
SAM = os.path.join(WORK, "data", "balanced_sam2")
DST = os.path.join(WORK, "data", "balanced_sam2cp")
IOU_MIN, MAX_OVERLAP, SEED = 0.85, 0.10, 0
rnd = random.Random(SEED)
nprnd = np.random.RandomState(SEED)
NAMES = yaml.safe_load(open(os.path.join(ORIG, "data.yaml")))["names"]
S = 640

# --- 1) classes faibles (AP val moyenne des 3 graines baseline) ------------------------------
ap = {}
for c in NAMES:
    ap[c] = statistics.mean(json.load(open(os.path.join(WORK, "runs", "baseline_s%d" % i, "record.json")))
                            ["eval"]["val"]["per_class"][c]["mask_mAP50_95"] for i in range(3))
weak = [c for c, _ in sorted(ap.items(), key=lambda x: x[1])[:3]]
WEAK_IDS = [NAMES.index(c) for c in weak]
print("AP val moyenne baseline :", {k: round(v, 3) for k, v in ap.items()})
print("Classes ciblées :", weak)


def read_lab(p):
    out = []
    for l in open(p).read().splitlines():
        v = l.split()
        if v:
            out.append((int(v[0]), np.array([float(x) for x in v[1:]]).reshape(-1, 2)))
    return out


def raster(pts):
    m = np.zeros((S, S), np.uint8)
    cv2.fillPoly(m, [np.round(pts * S).astype(np.int32)], 1)
    return m


# --- 2) objets sources : train original, classe faible, IoU SAM/humain >= 0.85 ------------------
ious = collections.defaultdict(list)
for r in csv.DictReader(open(os.path.join(WORK, "reports", "p3_sam2_iou.csv"))):
    ious[r["image"]].append(float(r["iou_sam_vs_origine"]))
train_stems = sorted(f[:-4] for f in os.listdir(os.path.join(ORIG, "train", "labels")))
sources = collections.defaultdict(list)            # classe -> [(stem, polygone SAM)]
for st in train_stems:
    if "__aug_" in st:
        continue
    sam_objs = read_lab(os.path.join(SAM, "train", "labels", st + ".txt"))
    for k, (c, pts) in enumerate(sam_objs):
        if c in WEAK_IDS and ious[st][k] >= IOU_MIN:
            sources[c].append((st, pts))

# --- 3) budget par classe ------------------------------------------------------------------------
before = collections.Counter()
for st in train_stems:
    for c, _ in read_lab(os.path.join(ORIG, "train", "labels", st + ".txt")):
        before[c] += 1
med = statistics.median(before.values())
budget = {c: int(max(med - before[c], 0.30 * before[c])) for c in WEAK_IDS}
print("Médiane des comptes : %d | budget de collages : %s" % (med, {NAMES[c]: b for c, b in budget.items()}))
print("Objets sources propres : %s" % {NAMES[c]: len(v) for c, v in sources.items()})

# --- 4) préparation du dataset de sortie ----------------------------------------------------------
if os.path.exists(DST):
    shutil.rmtree(DST)
for s in ["train", "val", "test"]:
    os.makedirs(os.path.join(DST, s, "images"))
    os.makedirs(os.path.join(DST, s, "labels"))
    for f in os.listdir(os.path.join(ORIG, s, "images")):
        os.link(os.path.join(ORIG, s, "images", f), os.path.join(DST, s, "images", f))
    for f in os.listdir(os.path.join(ORIG, s, "labels")):
        shutil.copy2(os.path.join(ORIG, s, "labels", f), os.path.join(DST, s, "labels", f))
d = yaml.safe_load(open(os.path.join(ORIG, "data.yaml")))
d["path"] = DST
yaml.safe_dump(d, open(os.path.join(DST, "data.yaml"), "w"), sort_keys=False, allow_unicode=True)

# --- 5) collages ------------------------------------------------------------------------------------
cache = {}


def cutout(stem, pts):
    """Découpe exacte des pixels du masque SAM : (image BGR recadrée, masque 0/1 recadré)."""
    if stem not in cache:
        cache.clear()
        cache[stem] = cv2.imread(os.path.join(ORIG, "train", "images", stem + ".jpg"))
    img = cache[stem]
    m = raster(pts)
    ys, xs = np.where(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return img[y0:y1, x0:x1].copy(), m[y0:y1, x0:x1].copy()


targets = [s for s in train_stems]
modified = {}                                   # stem -> (image, [lignes ajoutées])
examples = []
added = collections.Counter()
fails = 0
jobs = [c for c in WEAK_IDS for _ in range(budget[c])]
rnd.shuffle(jobs)
for c in jobs:
    src_stem, pts = rnd.choice(sources[c])
    crop, cm = cutout(src_stem, pts)
    s = rnd.uniform(0.7, 1.3)
    h, w = max(2, int(crop.shape[0] * s)), max(2, int(crop.shape[1] * s))
    if h >= S - 2 or w >= S - 2:
        fails += 1
        continue
    crop = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
    cm = cv2.resize(cm, (w, h), interpolation=cv2.INTER_NEAREST)
    if rnd.random() < 0.5:
        crop, cm = crop[:, ::-1], cm[:, ::-1]
    for _ in range(40):                          # cible au hasard (autre image), position sans recouvrement
        tgt = rnd.choice(targets)
        if tgt.split("__aug_")[0] == src_stem:
            continue
        img, extra = modified.get(tgt, (None, []))
        if img is None:
            img = cv2.imread(os.path.join(ORIG, "train", "images", tgt + ".jpg"))
        occ = np.zeros((S, S), np.uint8)
        for _, p in read_lab(os.path.join(ORIG, "train", "labels", tgt + ".txt")):
            occ |= raster(p)
        for l in extra:
            v = l.split()
            occ |= raster(np.array([float(x) for x in v[1:]]).reshape(-1, 2))
        y, x = rnd.randint(0, S - h), rnd.randint(0, S - w)
        if (occ[y:y + h, x:x + w] & cm).sum() > MAX_OVERLAP * cm.sum():
            continue
        # bord adouci : alpha flou sur 3 px, mais le label = masque binaire exact
        alpha = cv2.GaussianBlur(cm.astype(np.float32), (5, 5), 0)[..., None]
        roi = img[y:y + h, x:x + w].astype(np.float32)
        img[y:y + h, x:x + w] = (alpha * crop + (1 - alpha) * roi).astype(np.uint8)
        full = np.zeros((S, S), np.uint8)
        full[y:y + h, x:x + w] = cm
        cnts, _ = cv2.findContours(full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = cv2.approxPolyDP(max(cnts, key=cv2.contourArea), 1.0, True).reshape(-1, 2)
        if len(cnt) < 3:
            break
        line = "%d %s" % (c, " ".join("%.6f" % min(1, max(0, v)) for v in (cnt / S).flatten()))
        modified[tgt] = (img, extra + [line])
        added[c] += 1
        if len(examples) < 8 and tgt not in [e[0] for e in examples]:
            examples.append((tgt, src_stem, NAMES[c]))
        break
    else:
        fails += 1

for tgt, (img, extra) in modified.items():
    p_img = os.path.join(DST, "train", "images", tgt + ".jpg")
    os.remove(p_img)                             # on remplace le lien physique par une nouvelle image
    cv2.imwrite(p_img, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    with open(os.path.join(DST, "train", "labels", tgt + ".txt"), "a") as f:
        txt = open(os.path.join(ORIG, "train", "labels", tgt + ".txt")).read()
        if txt and not txt.endswith("\n"):
            f.write("\n")
        f.write("\n".join(extra) + "\n")

# --- 6) statistiques + planche d'exemples -------------------------------------------------------------
with open(os.path.join(WORK, "reports", "p3_sam2cp_stats.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["classe", "AP_val_baseline", "instances_avant", "collages_ajoutes", "instances_apres", "sources_propres"])
    for i, n in enumerate(NAMES):
        w.writerow([n, round(ap[n], 4), before[i], added[i], before[i] + added[i], len(sources.get(i, []))])
print("Collages réussis : %s | échecs (pas de place) : %d | images modifiées : %d"
      % ({NAMES[c]: added[c] for c in WEAK_IDS}, fails, len(modified)))

COL = {"Fabrics": (200, 0, 255), "Other": (0, 220, 255), "Wood": (0, 75, 150), "Cardboar": (52, 140, 255)}
tiles = []
for tgt, src, cname in examples[:8]:
    img = cv2.imread(os.path.join(DST, "train", "images", tgt + ".jpg"))
    over = img.copy()
    lines = open(os.path.join(DST, "train", "labels", tgt + ".txt")).read().splitlines()
    n_orig = len([l for l in open(os.path.join(ORIG, "train", "labels", tgt + ".txt")).read().splitlines() if l.strip()])
    for j, l in enumerate(l for l in lines if l.strip()):
        v = l.split()
        pts = np.round(np.array([float(x) for x in v[1:]]).reshape(-1, 2) * S).astype(np.int32)
        col = (0, 255, 0) if j < n_orig else (0, 0, 255)          # vert = humain d'origine, rouge = collé
        cv2.polylines(over, [pts], True, col, 2)
    cv2.putText(over, "colle: %s (rouge) | humain: vert" % cname, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
    cv2.putText(over, "colle: %s (rouge) | humain: vert" % cname, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    tiles.append(cv2.resize(over, (400, 400)))
while len(tiles) < 8:
    tiles.append(np.full((400, 400, 3), 255, np.uint8))
grid = np.vstack([np.hstack(tiles[i * 4:(i + 1) * 4]) for i in range(2)])
cv2.imwrite(os.path.join(WORK, "reports", "p3_sam2cp_examples.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
print("Planche : reports/p3_sam2cp_examples.jpg")
