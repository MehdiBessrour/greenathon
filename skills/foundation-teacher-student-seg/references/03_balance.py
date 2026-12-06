# -*- coding: utf-8 -*-
"""
03_balance.py — Équilibrage du TRAIN uniquement (val et test restent intacts).

Méthode "repeat factor" (sur-échantillonnage) :
  - on compte les instances par classe dans le train ;
  - cible = la médiane des comptes par classe ;
  - chaque classe rare reçoit un facteur r_c = cible / compte (au moins 1) ;
  - une image est répétée selon le plus grand facteur des classes qu'elle contient,
    plafonné à 4x (l'original + 3 copies au maximum) ;
  - on ajuste les facteurs quelques fois pour que les classes rares arrivent près de la cible ;
  - chaque copie reçoit une transformation géométrique DIFFÉRENTE (miroir, rotation 90°...)
    appliquée à l'image ET aux polygones : les copies ne sont pas des doublons exacts.

Les polygones (masques) restent des polygones : rien n'est converti en boîtes.

Sorties :
  work/data/balanced/{train,val,test}/{images,labels}  +  work/data/balanced/data.yaml
  work/reports/p1_class_balance.png   graphique avant / après
  work/reports/p1_class_balance.csv
  work/data/balanced/train_copies.csv   liste des copies créées (image source, transformation)
Lancer :  python work/scripts/03_balance.py
"""
import csv
import math
import os
import random
import shutil
import statistics

import yaml
from PIL import Image

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE1 = os.path.join(WORK, "raw", "base1")
OUT = os.path.join(WORK, "data", "balanced")
SEED = 42
MAX_REPEAT = 4            # une image apparaît au plus 4 fois (original + 3 copies)

with open(os.path.join(BASE1, "data.yaml")) as f:
    NAMES = yaml.safe_load(f)["names"]
NC = len(NAMES)

# --- Transformations géométriques (image PIL + coordonnées normalisées x, y) -----------
# Chaque entrée : (nom, opération PIL, fonction sur un point (x, y) normalisé)
TRANSFORMS = [
    ("hflip",   Image.Transpose.FLIP_LEFT_RIGHT, lambda x, y: (1 - x, y)),
    ("vflip",   Image.Transpose.FLIP_TOP_BOTTOM, lambda x, y: (x, 1 - y)),
    ("rot90",   Image.Transpose.ROTATE_90,       lambda x, y: (y, 1 - x)),      # 90° sens anti-horaire
    ("rot180",  Image.Transpose.ROTATE_180,      lambda x, y: (1 - x, 1 - y)),
    ("rot270",  Image.Transpose.ROTATE_270,      lambda x, y: (1 - y, x)),      # 90° sens horaire
    ("transpose", Image.Transpose.TRANSPOSE,     lambda x, y: (y, x)),
    ("transverse", Image.Transpose.TRANSVERSE,   lambda x, y: (1 - y, 1 - x)),
]


def read_label(path):
    """Lit un fichier label YOLO-seg -> liste de (classe, [x1, y1, x2, y2, ...])."""
    objs = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                p = line.split()
                if p:
                    objs.append((int(p[0]), [float(v) for v in p[1:]]))
    return objs


def write_label(path, objs):
    with open(path, "w") as f:
        for c, pts in objs:
            f.write("%d %s\n" % (c, " ".join("%.6f" % min(1.0, max(0.0, v)) for v in pts)))


def src_paths(r):
    d = os.path.join(BASE1, r["split_orig"])
    return os.path.join(d, "images", r["file"]), os.path.join(d, "labels", r["stem"] + ".txt")


# --- Lecture du split -----------------------------------------------------------
with open(os.path.join(WORK, "data", "split.csv")) as f:
    rows = list(csv.DictReader(f))
for r in rows:
    r["objs"] = read_label(src_paths(r)[1])
    r["cnt"] = [sum(1 for c, _ in r["objs"] if c == k) for k in range(NC)]

train = [r for r in rows if r["split"] == "train"]
before = [sum(r["cnt"][k] for r in train) for k in range(NC)]
target = statistics.median(before)
print("Train avant équilibrage :", dict(zip(NAMES, before)))
print("Cible (médiane) : %.0f instances" % target)

# --- Calcul des facteurs de répétition (avec ajustement) ------------------------
rc = [max(1.0, target / b) for b in before]


def image_repeat(r, rc):
    f = max([rc[k] for k in range(NC) if r["cnt"][k] > 0] or [1.0])
    return min(float(MAX_REPEAT), f)


for it in range(20):   # ajustement : on corrige les facteurs selon le résultat attendu
    expected = [sum(r["cnt"][k] * image_repeat(r, rc) for r in train) for k in range(NC)]
    changed = False
    for k in range(NC):
        if before[k] < target:              # seules les classes rares sont poussées vers la cible
            new = max(1.0, rc[k] * target / expected[k])
            if abs(new - rc[k]) > 1e-3:
                rc[k], changed = new, True
    if not changed:
        break
print("Facteurs par classe :", {n: round(v, 2) for n, v in zip(NAMES, rc)})

# Nombre de copies par image : partie entière + arrondi aléatoire de la partie décimale
rnd = random.Random(SEED)
for r in train:
    f = image_repeat(r, rc)
    extra = math.floor(f) - 1 + (1 if rnd.random() < f - math.floor(f) else 0)
    r["extra"] = max(0, min(MAX_REPEAT - 1, extra))

# --- Écriture du dataset équilibré -------------------------------------------------
if os.path.exists(OUT):
    shutil.rmtree(OUT)     # on ne supprime QUE notre dossier de sortie, jamais raw/
for s in ["train", "val", "test"]:
    os.makedirs(os.path.join(OUT, s, "images"))
    os.makedirs(os.path.join(OUT, s, "labels"))

copies_log = []
after = [0] * NC
for r in rows:
    img_src, lab_src = src_paths(r)
    s = r["split"]
    # 1) l'original est copié tel quel (fichiers bruts)
    shutil.copy2(img_src, os.path.join(OUT, s, "images", r["file"]))
    write_label(os.path.join(OUT, s, "labels", r["stem"] + ".txt"), r["objs"])
    if s != "train":
        continue
    for k in range(NC):
        after[k] += r["cnt"][k]
    # 2) copies augmentées (train seulement), chacune avec une transformation différente
    if r["extra"]:
        tlist = rnd.sample(TRANSFORMS, r["extra"])
        im = Image.open(img_src).convert("RGB")
        for name, op, fn in tlist:
            new_stem = "%s__aug_%s" % (r["stem"], name)
            im.transpose(op).save(os.path.join(OUT, "train", "images", new_stem + ".jpg"), quality=95)
            new_objs = []
            for c, pts in r["objs"]:
                q = []
                for i in range(0, len(pts), 2):
                    q.extend(fn(pts[i], pts[i + 1]))
                new_objs.append((c, q))
            write_label(os.path.join(OUT, "train", "labels", new_stem + ".txt"), new_objs)
            copies_log.append([new_stem, r["stem"], name])
            for k in range(NC):
                after[k] += r["cnt"][k]

with open(os.path.join(OUT, "train_copies.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["copie", "source", "transformation"])
    w.writerows(copies_log)

# data.yaml (mêmes ids et même ordre de classes que base1)
with open(os.path.join(OUT, "data.yaml"), "w") as f:
    yaml.safe_dump({"path": OUT, "train": "train/images", "val": "val/images", "test": "test/images",
                    "nc": NC, "names": NAMES}, f, sort_keys=False, allow_unicode=True)

# --- Rapport CSV + graphique ---------------------------------------------------------
val_c = [sum(r["cnt"][k] for r in rows if r["split"] == "val") for k in range(NC)]
test_c = [sum(r["cnt"][k] for r in rows if r["split"] == "test") for k in range(NC)]
n_img_before = len(train)
n_img_after = len(train) + len(copies_log)
with open(os.path.join(WORK, "reports", "p1_class_balance.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["classe", "train_avant", "train_apres", "facteur", "val", "test"])
    for k in range(NC):
        w.writerow([NAMES[k], before[k], after[k], "%.2f" % (after[k] / before[k]), val_c[k], test_c[k]])
    w.writerow(["IMAGES_train", n_img_before, n_img_after, "%.2f" % (n_img_after / n_img_before), "", ""])

print("\n%-10s %8s %8s %7s" % ("classe", "avant", "après", "x"))
for k in range(NC):
    print("%-10s %8d %8d %7.2f" % (NAMES[k], before[k], after[k], after[k] / before[k]))
print("Images train : %d -> %d (%d copies augmentées)" % (n_img_before, n_img_after, len(copies_log)))
print("Ratio max/min : avant %.1f, après %.1f" % (max(before) / min(before), max(after) / min(after)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(10, 5))
x = range(NC)
ax.bar([i - 0.2 for i in x], before, width=0.4, label="Train avant (%d images)" % n_img_before, color="#9aa5b1")
ax.bar([i + 0.2 for i in x], after, width=0.4, label="Train après (%d images)" % n_img_after, color="#2a7ab8")
ax.axhline(target, ls="--", color="#c0392b", lw=1, label="Cible = médiane (%d)" % target)
for i in x:
    ax.text(i - 0.2, before[i], str(before[i]), ha="center", va="bottom", fontsize=8)
    ax.text(i + 0.2, after[i], str(after[i]), ha="center", va="bottom", fontsize=8)
ax.set_xticks(list(x))
ax.set_xticklabels(NAMES)
ax.set_ylabel("Nombre d'instances (masques)")
ax.set_title("Équilibrage du train par sur-échantillonnage + flips/rotations (val/test inchangés)")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(WORK, "reports", "p1_class_balance.png"), dpi=130)
print("Graphique : work/reports/p1_class_balance.png")
