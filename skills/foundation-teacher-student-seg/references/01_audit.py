# -*- coding: utf-8 -*-
"""
01_audit.py — Audit de base1 (images originales, sans augmentation Roboflow).

Ce script NE MODIFIE PAS les données. Il :
  1. regroupe toutes les images de base1 (train + valid + test officiels) ;
  2. vérifie que chaque image a son fichier label (et inversement) ;
  3. compte les instances par classe, les images par classe, la taille des masques ;
  4. calcule un "groupe source" pour chaque image (même photo / même vidéo) ;
  5. mesure la fuite : images de valid/test officiels dont le groupe existe aussi dans train.

Sorties :
  work/data/pool.csv              une ligne par image (split officiel, groupe, comptes par classe)
  work/reports/p1_audit_classes.csv
  work/reports/p1_audit.txt       résumé texte
Lancer :  python work/scripts/01_audit.py
"""
import csv
import os
import re
from collections import Counter, defaultdict

import yaml

# --- Chemins -----------------------------------------------------------------
WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE1 = os.path.join(WORK, "raw", "base1")
OUT_DATA = os.path.join(WORK, "data")
OUT_REP = os.path.join(WORK, "reports")
os.makedirs(OUT_DATA, exist_ok=True)
os.makedirs(OUT_REP, exist_ok=True)

SPLITS = ["train", "valid", "test"]          # splits officiels de base1
IMG_EXT = (".jpg", ".jpeg", ".png")
FRAME_WINDOW = 100                          # frames vidéo voisines (< 100 frames d'écart) = même groupe

# --- Noms des classes (ordre officiel du data.yaml) --------------------------
with open(os.path.join(BASE1, "data.yaml")) as f:
    NAMES = yaml.safe_load(f)["names"]
NC = len(NAMES)


def base_name(stem):
    """Nom de la photo d'origine : on enlève le hash Roboflow '.rf.xxxx'."""
    return stem.split(".rf.")[0]


def source_group(stem):
    """Groupe source d'une image (pour éviter qu'une même scène soit dans 2 splits).
    Retourne (groupe, motif)."""
    b = base_name(stem)
    m = re.match(r"^frame_(\d+)_patch_\d+_\d+", b)
    if m:   # vidéo : patches d'une frame + frames voisines (fenêtre de 100 frames)
        n = int(m.group(1))
        return "video_w%04d" % (n // FRAME_WINDOW), "frame_patch"
    m = re.match(r"^renamed_(DJI_\d+)_tile", b)
    if m:   # photo drone DJI découpée en tuiles : toutes les tuiles ensemble
        return m.group(1), "dji_tile"
    return "photo_" + b, "autre"            # autre : nom de base avant '.rf.'


def frame_group(stem):
    """Groupe plus fin (une seule frame), juste pour information."""
    m = re.match(r"^frame_(\d+)_patch", base_name(stem))
    return ("frame_%d" % int(m.group(1))) if m else source_group(stem)[0]


def poly_area(coords):
    """Aire d'un polygone normalisé (formule du lacet), en fraction de l'image."""
    xs, ys = coords[0::2], coords[1::2]
    n = len(xs)
    s = 0.0
    for i in range(n):
        j = (i + 1) % n
        s += xs[i] * ys[j] - xs[j] * ys[i]
    return abs(s) / 2.0


rows = []
problems = []
areas = defaultdict(list)                       # aires par classe
for split in SPLITS:
    img_dir = os.path.join(BASE1, split, "images")
    lab_dir = os.path.join(BASE1, split, "labels")
    imgs = {os.path.splitext(f)[0]: f for f in os.listdir(img_dir) if f.lower().endswith(IMG_EXT)}
    labs = {os.path.splitext(f)[0] for f in os.listdir(lab_dir) if f.endswith(".txt")}
    # Vérification des paires image / label
    for s in sorted(set(imgs) - labs):
        problems.append("%s: image sans label: %s" % (split, s))
    for s in sorted(labs - set(imgs)):
        problems.append("%s: label sans image: %s" % (split, s))

    for stem, fname in sorted(imgs.items()):
        counts = [0] * NC
        lab_path = os.path.join(lab_dir, stem + ".txt")
        if os.path.exists(lab_path):
            with open(lab_path) as f:
                for k, line in enumerate(f):
                    p = line.split()
                    if not p:
                        continue
                    c = int(p[0])
                    vals = [float(v) for v in p[1:]]
                    if c < 0 or c >= NC or len(vals) < 6 or len(vals) % 2:
                        problems.append("%s/%s ligne %d invalide" % (split, stem, k + 1))
                        continue
                    counts[c] += 1
                    areas[c].append(poly_area(vals))
        g, motif = source_group(stem)
        rows.append({"stem": stem, "file": fname, "split_orig": split, "group": g,
                     "frame_group": frame_group(stem), "motif": motif,
                     "n_obj": sum(counts), **{NAMES[i]: counts[i] for i in range(NC)}})

# --- Écriture de pool.csv -----------------------------------------------------
cols = ["stem", "file", "split_orig", "group", "frame_group", "motif", "n_obj"] + NAMES
with open(os.path.join(OUT_DATA, "pool.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)

# --- Statistiques par classe -----------------------------------------------------
def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))] if v else 0.0

IMG_PX = 640 * 640  # toutes les images de base1 font 640x640
lines = []
P = lines.append
P("=== AUDIT base1 ===")
P("Images par split officiel : " + ", ".join("%s=%d" % (s, sum(r["split_orig"] == s for r in rows)) for s in SPLITS))
P("Total images : %d   |  images sans objet (fond) : %d" % (len(rows), sum(r["n_obj"] == 0 for r in rows)))
P("Problèmes paires/labels : %d" % len(problems))
for p in problems[:20]:
    P("   " + p)
P("")
P("%-10s %10s %10s %12s %12s %12s" % ("classe", "instances", "images", "aire_med_px", "aire_p10_px", "aire_p90_px"))
with open(os.path.join(OUT_REP, "p1_audit_classes.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "classe", "instances", "images", "aire_mediane_px", "aire_p10_px", "aire_p90_px",
                "petits_<32x32", "moyens", "grands_>96x96"])
    for i, n in enumerate(NAMES):
        inst = sum(r[n] for r in rows)
        nimg = sum(r[n] > 0 for r in rows)
        a = [x * IMG_PX for x in areas[i]]
        small = sum(x < 32 * 32 for x in a)
        large = sum(x > 96 * 96 for x in a)
        w.writerow([i, n, inst, nimg, round(pct(a, .5)), round(pct(a, .1)), round(pct(a, .9)),
                    small, len(a) - small - large, large])
        P("%-10s %10d %10d %12.0f %12.0f %12.0f   (petits %d / moyens %d / grands %d)" %
          (n, inst, nimg, pct(a, .5), pct(a, .1), pct(a, .9), small, len(a) - small - large, large))
P("Total instances : %d" % sum(r["n_obj"] for r in rows))

# --- Groupes sources ---------------------------------------------------------------
P("")
P("Couverture des motifs de noms : " + ", ".join("%s=%d" % kv for kv in Counter(r["motif"] for r in rows).items()))
groups = Counter(r["group"] for r in rows)
P("Nombre de groupes sources : %d (fenêtre vidéo = %d frames)" % (len(groups), FRAME_WINDOW))
for motif in ["frame_patch", "dji_tile", "autre"]:
    gs = {r["group"] for r in rows if r["motif"] == motif}
    P("   %-12s : %d groupes" % (motif, len(gs)))
P("Plus gros groupes : " + ", ".join("%s(%d)" % kv for kv in groups.most_common(5)))
P("Noms de base en double (même tuile exportée 2 fois) : %d" %
  sum(v > 1 for v in Counter(base_name(r["stem"]) for r in rows).values()))

# --- Fuite entre splits officiels --------------------------------------------------
P("")
P("=== FUITE dans les splits officiels ===")
for key, label in [("group", "groupe source (fenêtre vidéo)"), ("frame_group", "même frame / même photo")]:
    train_g = {r[key] for r in rows if r["split_orig"] == "train"}
    for s in ["valid", "test"]:
        sub = [r for r in rows if r["split_orig"] == s]
        leak = sum(r[key] in train_g for r in sub)
        P("%-6s : %d / %d images (%.1f%%) partagent un %s avec train" % (s, leak, len(sub), 100.0 * leak / len(sub), label))
train_b = {base_name(r["stem"]) for r in rows if r["split_orig"] == "train"}
for s in ["valid", "test"]:
    sub = [r for r in rows if r["split_orig"] == s]
    P("%-6s : %d images ont exactement la même tuile d'origine dans train" % (s, sum(base_name(r["stem"]) in train_b for r in sub)))

txt = "\n".join(lines)
print(txt)
with open(os.path.join(OUT_REP, "p1_audit.txt"), "w") as f:
    f.write(txt + "\n")
