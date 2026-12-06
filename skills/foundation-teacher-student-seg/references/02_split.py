# -*- coding: utf-8 -*-
"""
02_split.py — Nouveau découpage train / val / test SANS fuite.

Principe :
  - on part de work/data/pool.csv (créé par 01_audit.py) ;
  - on découpe par GROUPE source : toutes les images d'un même groupe vont dans le même split,
    donc une scène vue en train n'est jamais revue en val ou en test ;
  - cible : ~70 % train / ~15 % val / ~15 % test, en gardant pour chaque classe des proportions
    proches de la cible (découpage "stratifié") ;
  - méthode gloutonne : on prend les groupes du plus gros au plus petit et on met chaque groupe
    dans le split où il rapproche le plus les comptes de la cible ;
  - puis amélioration locale (déplacement de groupes un par un) ;
  - on essaie plusieurs graines (42, 43, ...) et on garde la meilleure.

Sorties :
  work/data/split.csv                 une ligne par image, colonne 'split' = train / val / test
  work/reports/p1_split_counts.csv    instances et images par classe et par split
Lancer :  python work/scripts/02_split.py
"""
import csv
import os
import random
from collections import defaultdict

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POOL = os.path.join(WORK, "data", "pool.csv")
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}
SEEDS = list(range(42, 42 + 30))         # 30 graines essayées, la première est 42

with open(POOL) as f:
    rows = list(csv.DictReader(f))
NAMES = [c for c in rows[0].keys() if c not in ("stem", "file", "split_orig", "group", "frame_group", "motif", "n_obj")]
SPLITS = list(TARGET)

# --- Comptes par groupe : [instances classe 0..6, nombre d'images] -------------------
gcount = defaultdict(lambda: [0] * (len(NAMES) + 1))
for r in rows:
    v = gcount[r["group"]]
    for i, n in enumerate(NAMES):
        v[i] += int(r[n])
    v[-1] += 1
total = [sum(v[i] for v in gcount.values()) for i in range(len(NAMES) + 1)]


def cost(cur):
    """Écart total (au carré) entre les proportions obtenues et la cible, toutes classes + images."""
    c = 0.0
    for s in SPLITS:
        for i in range(len(total)):
            c += (cur[s][i] / total[i] - TARGET[s]) ** 2
    return c


def make_split(seed):
    rnd = random.Random(seed)
    groups = list(gcount)
    rnd.shuffle(groups)
    # gros groupes d'abord (plus difficiles à placer), ordre aléatoire entre groupes de taille proche
    groups.sort(key=lambda g: -(gcount[g][-1] + rnd.random() * 3))
    cur = {s: [0] * len(total) for s in SPLITS}
    assign = {}
    for g in groups:
        best, best_c = None, None
        for s in SPLITS:
            for i in range(len(total)):
                cur[s][i] += gcount[g][i]
            c = cost(cur)
            for i in range(len(total)):
                cur[s][i] -= gcount[g][i]
            if best_c is None or c < best_c:
                best, best_c = s, c
        assign[g] = best
        for i in range(len(total)):
            cur[best][i] += gcount[g][i]
    # Amélioration locale : on essaie de déplacer chaque groupe vers un autre split,
    # et on garde le déplacement s'il rapproche les proportions de la cible.
    improved = True
    while improved:
        improved = False
        for g in groups:
            src = assign[g]
            base_c = cost(cur)
            for s in SPLITS:
                if s == src:
                    continue
                for i in range(len(total)):
                    cur[src][i] -= gcount[g][i]
                    cur[s][i] += gcount[g][i]
                if cost(cur) < base_c - 1e-12:
                    assign[g] = s
                    improved = True
                    break
                for i in range(len(total)):   # annuler le déplacement
                    cur[src][i] += gcount[g][i]
                    cur[s][i] -= gcount[g][i]
    # score final = écart maximal (en points de %) entre une proportion et sa cible
    worst = max(abs(cur[s][i] / total[i] - TARGET[s]) for s in SPLITS for i in range(len(total)))
    return assign, cur, worst


results = []
for seed in SEEDS:
    assign, cur, worst = make_split(seed)
    results.append((worst, seed, assign, cur))
    print("graine %d : écart max à la cible = %.2f points" % (seed, 100 * worst))
results.sort(key=lambda x: x[0])
worst, seed, assign, cur = results[0]
print("\n>>> Graine retenue : %d (écart max %.2f points)" % (seed, 100 * worst))

# --- Écriture de split.csv --------------------------------------------------------
with open(os.path.join(WORK, "data", "split.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["stem", "file", "split_orig", "group", "split"])
    for r in rows:
        w.writerow([r["stem"], r["file"], r["split_orig"], r["group"], assign[r["group"]]])

# --- Tableau des comptes ----------------------------------------------------------
ngroups = {s: sum(1 for g in assign if assign[g] == s) for s in SPLITS}
with open(os.path.join(WORK, "reports", "p1_split_counts.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["classe"] + ["%s_instances" % s for s in SPLITS] + ["%s_%%" % s for s in SPLITS])
    print("\n%-10s" % "classe" + "".join("%10s" % s for s in SPLITS) + "   (%% train/val/test)")
    for i, n in enumerate(NAMES + ["IMAGES"]):
        vals = [cur[s][i] for s in SPLITS]
        pcts = [100.0 * v / total[i] for v in vals]
        w.writerow([n] + vals + ["%.1f" % p for p in pcts])
        print("%-10s" % n + "".join("%10d" % v for v in vals) + "   (%s)" % " / ".join("%.1f" % p for p in pcts))
    w.writerow(["GROUPES"] + [ngroups[s] for s in SPLITS])
print("GROUPES   " + "".join("%10d" % ngroups[s] for s in SPLITS))

# Contrôle : aucun groupe dans deux splits
seen = defaultdict(set)
for r in rows:
    seen[r["group"]].add(assign[r["group"]])
assert all(len(v) == 1 for v in seen.values())
print("Contrôle OK : aucun groupe source n'est partagé entre deux splits.")
