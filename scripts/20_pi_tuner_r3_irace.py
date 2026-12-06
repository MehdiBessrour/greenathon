# -*- coding: utf-8 -*-
"""
20_pi_tuner_r3_irace.py — Tuner Raspberry Pi, TOUR 3 : « course itérée » (iterated racing, style irace)
sur le MODÈLE FINAL (final_sam2cp_e120, NCNN FP16).

Pourquoi une 3e méthode : la latence mesurée est BRUITÉE (chaleur, ordonnanceur) et les écarts restants entre bons réglages
sont petits (quelques %). Les méthodes « une mesure par réglage » (TPE, MOTPE) peuvent alors choisir un réglage chanceux.
La course (F-Race, Birattari et al. 2002 ; irace, López-Ibáñez et al. 2016) compare les candidats sur les MÊMES
« instances » (paquets d'images de validation différents), élimine statistiquement les moins bons (test de Friedman +
différence critique de Nemenyi), et concentre le budget sur les meilleurs. Puis on ré-échantillonne autour des élites.

  - Démarrage : réglage actuel du jury + élites des tours 1 et 2 + candidats tirés au hasard.
  - Instance = 25 images de validation (paquet différent à chaque instance), chauffe 5 images.
  - Critère de course : latence MOYENNE bout en bout (rangs par instance). Contraintes finales : FPS >= 10,3 et p95 <= 145 ms.
  - Itération 2 : 8 nouveaux candidats par mutation des élites (prob. 0,3 par paramètre) + les élites.
  - Finale : élites + réglage actuel, protocole complet (300 images val, repos 15 s pour l'énergie), 2 passages alternés ;
    choix = énergie minimale parmi les faisables, à 3 % près on préfère la latence p95 la plus basse.
  - Prédictions identiques à la référence vérifiées (30 images) avant d'adopter un réglage.
Règles : 640x640, bout en bout, validation uniquement, pas de cache, post-traitement inchangé, Chromium fermé, pas de sudo.
Usage :  python work/scripts/20_pi_tuner_r3_irace.py [--minutes 40]
"""
import argparse
import datetime
import itertools
import json
import math
import os
import pickle
import random
import statistics
import subprocess
import time

import numpy as np

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT = os.path.join(WORK, "pi_a_copier")
OUT = os.path.join(WORK, "runs_pi_tuner_r3")
PI = "host@10.123.72.142"
KEY = os.path.expanduser("~/.ssh/id_ed25519_pi")
SSH = ["ssh", "-n", "-i", KEY, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", PI]
SCP = ["scp", "-q", "-i", KEY]
ap = argparse.ArgumentParser()
ap.add_argument("--minutes", type=float, default=40)
args = ap.parse_args()
os.makedirs(OUT, exist_ok=True)
LOGF = open(os.path.join(OUT, "pi_tuner_r3.log"), "a")
T0 = time.time()
rnd = random.Random(3)
SPACE = {"threads": [2, 3, 4], "blocktime": [0, 1, 5, 20, 50], "cv_threads": [-1, 0, 1, 2], "affinity": ["tous", "c123"],
         "bf16": [0, 1], "powersave": [0, 2], "omp_wait": ["defaut", "passive", "active"], "lightmode": [0, 1], "packing": [0, 1]}
FIXED = {"fp16_arith": 1, "winograd": 0, "sgemm": 0, "pool": 0}
INC = {"threads": 4, "blocktime": 20, "cv_threads": -1, "affinity": "tous", "bf16": 0, "powersave": 0, "omp_wait": "defaut",
       "lightmode": 1, "packing": 1}                                        # réglage actuel du jury (tour 1)
R2 = {"threads": 4, "blocktime": 5, "cv_threads": 1, "affinity": "c123", "bf16": 1, "powersave": 2, "omp_wait": "defaut",
      "lightmode": 1, "packing": 1}                                         # élite du tour 2 (sur YOLO26)
INST_N, N_INST_MAX, MIN_INST = 25, 10, 4
# valeurs critiques q_alpha (Nemenyi, alpha = 0,05) pour k candidats
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268,
       13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426}


def log(*a):
    m = "%s %s" % (datetime.datetime.now().strftime("%H:%M:%S"), " ".join(str(x) for x in a))
    print(m, flush=True)
    LOGF.write(m + "\n"); LOGF.flush()


def ssh(cmd, timeout=900):
    return subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=timeout).stdout


def key(c):
    return json.dumps(c, sort_keys=True)


def bench(c, n, name, offset=0, idle=0, warmup=5, preds=False):
    p = dict(FIXED, **c)
    env = "GRN_AFFINITY=%s %s %s" % (p["affinity"], "OMP_WAIT_POLICY=%s" % p["omp_wait"].upper() if p["omp_wait"] != "defaut" else "",
                                    "taskset -c 1-3" if p["affinity"] == "c123" else "")
    flags = " ".join("--%s %s" % (k, p[k]) for k in ("threads", "fp16_arith", "packing", "winograd", "sgemm", "lightmode", "pool",
                                                       "bf16", "blocktime", "cv_threads", "powersave"))
    sp = "--save_preds /tmp/%s.pkl" % name if preds else ""
    ssh("cd ~/grn && %s ~/grn/venv/bin/python bench_pi.py --model model_final --images images_val300 --n %d --offset %d "
        "--idle %s --warmup %d --fastmask 1 %s %s --name %s --out resultats/r3/%s > /dev/null 2>&1"
        % (env, n, offset, idle, warmup, flags, sp, name, name))
    d = os.path.join(OUT, "raw", name)
    os.makedirs(d, exist_ok=True)
    subprocess.run(SCP + [PI + ":/home/host/grn/resultats/r3/%s/summary.json" % name, d + "/summary.json"])
    if preds:
        subprocess.run(SCP + [PI + ":/tmp/%s.pkl" % name, d + "/preds.pkl"])
    s = json.load(open(d + "/summary.json")) if os.path.exists(d + "/summary.json") else None
    return s, d + "/preds.pkl" if preds else None


def wait_ok():
    while True:
        out = ssh("pgrep -c chromium; pgrep -c -f '[b]ench_pi.py|[l]ive_server.py'").split()
        if len(out) >= 2 and out[0] == "0" and out[1] == "0":
            return
        log("Pi occupée (Chromium %s, autre calcul %s) : attente 30 s (on ne ferme rien)" % tuple((out + ["?", "?"])[:2]))
        time.sleep(30)


def chi2_sf(x, k):
    """P(Chi2_k > x) par la fonction gamma incomplète régularisée (série), sans scipy."""
    a, xx = k / 2.0, x / 2.0
    if xx <= 0:
        return 1.0
    s, term, n = 0.0, 1.0 / a, 0
    while abs(term) > 1e-12 and n < 500:
        s += term
        n += 1
        term *= xx / (a + n)
    lower = math.exp(-xx + a * math.log(xx) - math.lgamma(a)) * s
    return max(0.0, 1.0 - lower)


def race(cands, it):
    """Course : chaque instance évalue tous les candidats vivants ; élimination Friedman + Nemenyi."""
    alive = list(cands)
    perf = {key(c): [] for c in cands}
    fps = {key(c): [] for c in cands}
    for inst in range(N_INST_MAX):
        if len(alive) <= 2 or time.time() - T0 > args.minutes * 60:
            break
        off = (it * 97 + inst * INST_N) % 300
        order = alive[:]
        rnd.shuffle(order)                                    # ordre aléatoire dans chaque instance (dérive thermique)
        for c in order:
            wait_ok()
            s, _ = bench(c, INST_N, "it%d_i%d_%s" % (it, inst, abs(hash(key(c))) % 10 ** 6), offset=off)
            perf[key(c)].append(s["latence_bout_en_bout_ms"]["moyenne"] if s else 1e9)
            fps[key(c)].append(s["fps_bout_en_bout"] if s else 0)
        if inst + 1 >= MIN_INST:
            # rangs par instance (1 = plus rapide)
            k, N = len(alive), inst + 1
            R = np.zeros(k)
            for j in range(N):
                vals = [perf[key(c)][j] for c in alive]
                order_idx = np.argsort(vals)
                ranks = np.empty(k)
                ranks[order_idx] = np.arange(1, k + 1)
                R += ranks
            mr = R / N
            chi = 12 * N / (k * (k + 1)) * np.sum((mr - (k + 1) / 2) ** 2)
            p = chi2_sf(chi, k - 1)
            if p < 0.05:
                cd = Q05.get(k, 3.43) * math.sqrt(k * (k + 1) / (6.0 * N))
                best = mr.min()
                keep = [c for c, r in zip(alive, mr) if r - best <= cd]
                gone = len(alive) - len(keep)
                alive = keep
                log("it%d instance %d : Friedman p=%.4f, CD=%.2f -> %d éliminé(s), %d en course" % (it, N, p, cd, gone, len(alive)))
            else:
                log("it%d instance %d : Friedman p=%.3f (pas de différence significative), %d en course" % (it, N, p, len(alive)))
    alive.sort(key=lambda c: statistics.mean(perf[key(c)]))
    return alive, perf, fps


def mutate(c):
    d = dict(c)
    for k, v in SPACE.items():
        if rnd.random() < 0.3:
            d[k] = rnd.choice(v)
    return d


# --- Pause de la démo en direct, référence de prédictions -----------------------------------------------
log("Démo :", ssh('P=$(pgrep -f "[l]ive/live_server.py"); [ -n "$P" ] && kill -TERM $P && echo arrêtée || echo absente').strip())
subprocess.run(SCP + [os.path.join(KIT, "bench_pi.py"), PI + ":/home/host/grn/bench_pi.py"], check=True)
wait_ok()
_, refp = bench(dict(INC, packing=1), 30, "ref_preds", warmup=3, preds=True)
REF = pickle.load(open(refp, "rb"))


def identical(pk):
    o = pickle.load(open(pk, "rb"))
    ious = []
    for f, a in REF.items():
        b = o.get(f, [])
        if len(a) != len(b) or sorted(x[0] for x in a) != sorted(x[0] for x in b):
            return False, 0.0
        for c1, _, (y0, x0, y1, x1), p1 in a:
            m1 = np.zeros((640, 640), bool)
            m1[y0:y1, x0:x1] = np.unpackbits(p1)[:(y1 - y0) * (x1 - x0)].reshape(y1 - y0, x1 - x0).astype(bool)
            best = 0
            for c2, _, (v0, u0, v1, u1), p2 in b:
                if c2 != c1:
                    continue
                m2 = np.zeros((640, 640), bool)
                m2[v0:v1, u0:u1] = np.unpackbits(p2)[:(v1 - v0) * (u1 - u0)].reshape(v1 - v0, u1 - u0).astype(bool)
                best = max(best, (m1 & m2).sum() / max(1, (m1 | m2).sum()))
            ious.append(best)
    mi = float(np.mean(ious)) if ious else 1.0
    return mi >= 0.98, mi


# --- Itération 1 ------------------------------------------------------------------------------------------
cands = [INC, R2]
while len(cands) < 12:
    c = {k: rnd.choice(v) for k, v in SPACE.items()}
    if key(c) not in {key(x) for x in cands}:
        cands.append(c)
log("Itération 1 : %d candidats (réglage actuel, élite tour 2, 10 aléatoires)" % len(cands))
elites1, perf1, fps1 = race(cands, 1)
log("Élites itération 1 : %s" % [(statistics.mean(perf1[key(c)]), c) for c in elites1[:3]])
history = [{"it": 1, "cand": c, "lat_moy": perf1[key(c)], "fps": fps1[key(c)], "survivant": c in elites1} for c in cands]

# --- Itération 2 : mutation autour des élites ---------------------------------------------------------------
elite = elites1[:2]
cands2 = list(elite)
while len(cands2) < 10 and time.time() - T0 < args.minutes * 60:
    c = mutate(rnd.choice(elite))
    if key(c) not in {key(x) for x in cands2 + cands}:
        cands2.append(c)
if INC not in cands2:
    cands2.append(INC)
log("Itération 2 : %d candidats (élites + mutations + réglage actuel)" % len(cands2))
elites2, perf2, fps2 = race(cands2, 2)
history += [{"it": 2, "cand": c, "lat_moy": perf2[key(c)], "fps": fps2[key(c)], "survivant": c in elites2} for c in cands2]

# --- Finale : protocole complet (300 images val, énergie), 2 passages alternés ------------------------------
final = elites2[:2] + ([INC] if INC not in elites2[:2] else [])
res = {key(c): [] for c in final}
for rep in range(2):
    for c in (final if rep == 0 else final[::-1]):
        wait_ok()
        s, _ = bench(c, 300, "final_%d_%d" % (final.index(c), rep), idle=15, warmup=20)
        if s and s["throttled_vus"] in ([], ["0x0"]):
            res[key(c)].append(s)
            log("finale cand%d passage %d : FPS %.2f p95 %.0f ms %.3f J" % (final.index(c), rep, s["fps_bout_en_bout"],
                s["latence_bout_en_bout_ms"]["p95"], s["energie_J_par_image_nette"] or 0))
summ = []
for c in final:
    v = res[key(c)]
    if not v:
        continue
    m = {"cand": c, "fps": statistics.median([s["fps_bout_en_bout"] for s in v]),
         "p95": statistics.median([s["latence_bout_en_bout_ms"]["p95"] for s in v]),
         "p50": statistics.median([s["latence_bout_en_bout_ms"]["p50"] for s in v]),
         "j": statistics.median([s["energie_J_par_image_nette"] or 9 for s in v]),
         "w": statistics.median([s["puissance_W"]["nette"] or 0 for s in v]), "temp": max(s["temperature_max_c"] for s in v),
         "actuel": c == INC}
    ok, mi = (True, 1.0) if c == INC else identical(bench(c, 30, "chk_%d" % final.index(c), warmup=3, preds=True)[1])
    m.update(identique=ok, iou_ref=round(mi, 4), faisable=ok and m["fps"] >= 10.3 and m["p95"] <= 145)
    summ.append(m)
feas = [m for m in summ if m["faisable"]] or [m for m in summ if m["actuel"]]
jmin = min(m["j"] for m in feas)
best = min([m for m in feas if m["j"] <= jmin * 1.03], key=lambda m: m["p95"])
pts = lambda m: (6 if m["fps"] >= 10 else 4 if m["fps"] >= 5 else 2) + (4 if m["p95"] < 150 else 2 if m["p95"] <= 500 else 1)
log("CHOIX tour 3 : %s | FPS %.2f p95 %.0f ms %.3f J (%d/10 pts) ; réglage actuel : %s" % (
    best["cand"], best["fps"], best["p95"], best["j"], pts(best), [(m["fps"], m["p95"], m["j"]) for m in summ if m["actuel"]]))
if not best["actuel"]:
    with open(os.path.join(KIT, "pi_tuner_best.yaml"), "w") as f:
        f.write("# pi_tuner_best.yaml — config FIGÉE pour le modèle final, tour 3 (course itérée, 20_pi_tuner_r3_irace.py, %s)\n"
                % datetime.datetime.now().strftime("%d/%m/%Y %H:%M"))
        f.write("# sélection sur la VALIDATION ; post-traitement inchangé ; prédictions identiques vérifiées (IoU %.4f)\n" % best["iou_ref"])
        f.write("model_dir: model_final\n")
        for k, v in dict(FIXED, **best["cand"]).items():
            f.write("%s: %s\n" % (k, v))
        f.write("fastmask: 1\n")
    subprocess.run(SCP + [os.path.join(KIT, "pi_tuner_best.yaml"), PI + ":/home/host/grn/pi_tuner_best.yaml"])
    log("pi_tuner_best.yaml mis à jour")
else:
    log("Le réglage actuel reste le meilleur : pi_tuner_best.yaml inchangé")
json.dump({"history": history, "finale": summ, "choix": best, "points": pts(best), "duree_min": round((time.time() - T0) / 60, 1),
           "methode": "course itérée (F-Race / irace) : Friedman + Nemenyi, instances = paquets de 25 images val"},
          open(os.path.join(OUT, "pi_tuner_r3_summary.json"), "w"), indent=2, ensure_ascii=False, default=str)
log("Fini en %.0f min" % ((time.time() - T0) / 60))
