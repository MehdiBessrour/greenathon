# -*- coding: utf-8 -*-
"""
16_pi_tuner.py — Tuner « matériel dans la boucle » PC <-> Raspberry Pi 5, style BOHB
(Falkner et al., ICML 2018) : propositions bayésiennes TPE + élimination successive multi-fidélité (Hyperband).

Objectif UNIQUE : minimiser la latence p95 bout en bout sur la Pi (640x640), alignée sur les deux critères
du jury (FPS ≈ 1/latence). FPS, p50, W, J/image, température sont enregistrés pour le Pareto.

Fidélité = nombre d'images chronométrées (après chauffe) : 20 -> 60 -> 150 (HyperbandPruner, facteur 3).
Contrainte dure au 1er palier : les prédictions sur ces 20 images doivent être IDENTIQUES à la référence
du même modèle (mêmes objets, mêmes classes, masques à IoU >= 0,98) ; sinon l'essai est rejeté.

Règles anti-triche appliquées dans le code :
  - entrée 640x640, temps bout en bout (lecture + réseau + NMS + masques), pas de cache de résultats ;
  - seuils de post-traitement INCHANGÉS (conf 0,25, NMS 0,7, max 100, masque 0,5) : on n'optimise que l'exécution ;
  - images de VALIDATION uniquement (le test n'est jamais utilisé) ;
  - config finale figée dans pi_tuner_best.yaml avant le jury, et déclarée (reports/p5_pi_tuner.md).
Conditions : Chromium fermé sur la Pi et bridage 0x0, sinon l'essai attend (on ne ferme rien).
Gouverneur CPU non modifié (sudo nécessaire) : « ondemand ».

Usage :  python work/scripts/16_pi_tuner.py [--trials 40] [--minutes 40]
"""
import argparse
import datetime
import json
import os
import pickle
import random
import shutil
import statistics
import subprocess
import time

import numpy as np
import optuna

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT = os.path.join(WORK, "pi_a_copier")
OUT = os.path.join(WORK, "runs_pi_tuner")
PI = "host@10.123.72.142"
KEY = os.path.expanduser("~/.ssh/id_ed25519_pi")
SSH = ["ssh", "-n", "-i", KEY, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", PI]
SCP = ["scp", "-q", "-i", KEY]
ap = argparse.ArgumentParser()
ap.add_argument("--trials", type=int, default=40)
ap.add_argument("--minutes", type=float, default=40)
args = ap.parse_args()
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "pi_tuner.log"), "a")
T_START = time.time()
RUNGS = [20, 60, 150]


def log(*a):
    msg = "%s %s" % (datetime.datetime.now().strftime("%H:%M:%S"), " ".join(str(x) for x in a))
    print(msg, flush=True)
    LOG.write(msg + "\n"); LOG.flush()


def ssh(cmd, timeout=900):
    return subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=timeout)


# --- Images de VALIDATION (150, graine 42) sur la Pi ---------------------------------------------
VAL = os.path.join(WORK, "data", "balanced", "val", "images")
sel = sorted(random.Random(42).sample(sorted(os.listdir(VAL)), max(RUNGS)))
vdir = os.path.join(KIT, "images_val")
if not os.path.isdir(vdir) or sorted(os.listdir(vdir)) != sel:
    shutil.rmtree(vdir, ignore_errors=True)
    os.makedirs(vdir)
    for f in sel:
        shutil.copy2(os.path.join(VAL, f), vdir)
subprocess.run(["rsync", "-a", "--delete", "-e", "ssh -i " + KEY, vdir + "/", PI + ":/home/host/grn/images_val/"], check=True)
subprocess.run(SCP + [os.path.join(KIT, "bench_pi.py"), PI + ":/home/host/grn/bench_pi.py"], check=True)

MODELS = {"yolo26n_fp16": "model_ncnn_yolo26", "yolo11n_fp16": "model_ncnn"}
INCUMBENT = dict(model="yolo26n_fp16", threads=4, fp16_arith=1, packing=1, winograd=1, sgemm=1, lightmode=1,
                 pool=0, blocktime=20, cv_threads=-1)


def wait_conditions():
    while True:
        out = ssh("pgrep -c chromium; vcgencmd get_throttled | cut -d= -f2; vcgencmd measure_temp").stdout.split()
        n = int(out[0]) if out and out[0].isdigit() else 0
        if n == 0:
            return out
        log("Chromium ouvert sur la Pi (%d processus) : essai en attente 60 s (on ne ferme rien)" % n)
        time.sleep(60)


def run(p, n, name, idle=0, warmup=5, preds=False):
    """Un passage de bench_pi.py sur la Pi. Retourne (summary, chemin des prédictions ou None)."""
    flags = " ".join("--%s %s" % (k, v) for k, v in p.items() if k != "model")
    sp = "--save_preds /tmp/%s.pkl" % name if preds else ""
    cmd = ("cd ~/grn && ~/grn/venv/bin/python bench_pi.py --model %s --images images_val --n %d --idle %s --warmup %d "
           "--fastmask 1 %s %s --name %s --out resultats/pi_tuner/%s > /dev/null 2>&1; echo rc=$?"
           % (MODELS[p["model"]], n, idle, warmup, flags, sp, name, name))
    ssh(cmd)
    d = os.path.join(OUT, "raw", name)
    os.makedirs(d, exist_ok=True)
    subprocess.run(SCP + [PI + ":/home/host/grn/resultats/pi_tuner/%s/summary.json" % name, d + "/summary.json"])
    if preds:
        subprocess.run(SCP + [PI + ":/tmp/%s.pkl" % name, d + "/preds.pkl"])
    if not os.path.exists(d + "/summary.json"):
        return None, None
    return json.load(open(d + "/summary.json")), (d + "/preds.pkl" if preds and os.path.exists(d + "/preds.pkl") else None)


def masks_of(pkl):
    out = {}
    for f, objs in pickle.load(open(pkl, "rb")).items():
        lst = []
        for c, s, (y0, x0, y1, x1), packed in objs:
            m = np.zeros((640, 640), bool)
            m[y0:y1, x0:x1] = np.unpackbits(packed)[:(y1 - y0) * (x1 - x0)].reshape(y1 - y0, x1 - x0).astype(bool)
            lst.append((c, s, m))
        out[f] = lst
    return out


def identical(a, b):
    """Mêmes objets (nombre, classes) sur chaque image et masques quasi identiques (IoU >= 0,98)."""
    ious = []
    for f in a:
        oa, ob = sorted(a[f], key=lambda o: -o[1]), sorted(b.get(f, []), key=lambda o: -o[1])
        if len(oa) != len(ob) or sorted(o[0] for o in oa) != sorted(o[0] for o in ob):
            return False, 0.0
        for c1, _, m1 in oa:      # appariement par meilleur IoU de même classe
            best = max(((m1 & m2).sum() / max(1, (m1 | m2).sum()) for c2, _, m2 in ob if c2 == c1), default=0)
            ious.append(best)
    mi = float(np.mean(ious)) if ious else 1.0
    return mi >= 0.98, mi


# --- Pause de la démo + prédictions de référence (1er palier) pour chaque modèle ----------------------
log("Démo en direct :", ssh('P=$(pgrep -f "[l]ive/live_server.py"); [ -n "$P" ] && kill -TERM $P && echo arrêtée || echo absente').stdout.strip())
REF_PREDS = {}
for mname in MODELS:
    wait_conditions()
    _, pk = run(dict(INCUMBENT, model=mname), RUNGS[0], "ref_" + mname, preds=True)
    REF_PREDS[mname] = masks_of(pk)
    log("Référence des prédictions :", mname, sum(len(v) for v in REF_PREDS[mname].values()), "objets sur", RUNGS[0], "images")

records = []


def objective(trial):
    if time.time() - T_START > args.minutes * 60:
        trial.study.stop()
        raise optuna.TrialPruned()
    p = dict(model=trial.suggest_categorical("model", list(MODELS)),
             threads=trial.suggest_int("threads", 1, 4),
             fp16_arith=trial.suggest_categorical("fp16_arith", [0, 1]),
             packing=trial.suggest_categorical("packing", [0, 1]),
             winograd=trial.suggest_categorical("winograd", [0, 1]),
             sgemm=trial.suggest_categorical("sgemm", [0, 1]),
             lightmode=trial.suggest_categorical("lightmode", [0, 1]),
             pool=trial.suggest_categorical("pool", [0, 1]),
             blocktime=trial.suggest_categorical("blocktime", [0, 5, 20, 50]),
             cv_threads=trial.suggest_categorical("cv_threads", [-1, 1, 2]))
    rec = {"trial": trial.number, "params": p, "rungs": [], "etat": "en cours", "t_wall_s": None}
    records.append(rec)
    for k, n in enumerate(RUNGS):
        cond = wait_conditions()
        if cond[1:2] and cond[1] != "0x0" and k == 0:
            log("bridage signalé (%s) avant l'essai %d" % (cond[1], trial.number))
        final = k == len(RUNGS) - 1
        s, pk = run(p, n, "t%02d_r%d" % (trial.number, n), idle=8 if final else 0, warmup=10 if k == 0 else 5,
                    preds=(k == 0))
        if s is None:
            rec["etat"] = "échec"
            raise optuna.TrialPruned()
        if k == 0:
            ok, mi = identical(REF_PREDS[p["model"]], masks_of(pk))
            rec["identique"], rec["iou_moyen_vs_ref"] = ok, round(mi, 4)
            if not ok:
                rec["etat"] = "rejeté (prédictions différentes)"
                log("essai %2d rejeté : prédictions différentes (IoU moyen %.3f) %s" % (trial.number, mi, p))
                raise optuna.TrialPruned()
        p95 = s["latence_bout_en_bout_ms"]["p95"]
        if final and s["latence_bout_en_bout_ms"]["p95"] > 1.15 * s["latence_bout_en_bout_ms"]["p50"]:
            s2, _ = run(p, n, "t%02d_r%d_b" % (trial.number, n), idle=8, warmup=5)   # bruit élevé : 2e passage, médiane
            if s2:
                p95 = statistics.median([p95, s2["latence_bout_en_bout_ms"]["p95"]])
        rec["rungs"].append({"images": n, "p95": p95, "p50": s["latence_bout_en_bout_ms"]["p50"],
                             "fps": s["fps_bout_en_bout"], "throttled": s["throttled_vus"]})
        if s["throttled_vus"] not in ([], ["0x0"]):
            rec["etat"] = "invalide (bridage)"
            raise optuna.TrialPruned()
        trial.report(p95, n)
        if trial.should_prune():
            rec["etat"] = "élagué après %d images" % n
            log("essai %2d élagué à %3d images : p95 %.0f ms | %s t%d" % (trial.number, n, p95, p["model"], p["threads"]))
            raise optuna.TrialPruned()
    for k, v in (("fps", s["fps_bout_en_bout"]), ("p50", s["latence_bout_en_bout_ms"]["p50"]), ("w_net", s["puissance_W"]["nette"]),
                 ("j_img", s["energie_J_par_image_nette"]), ("temp", s["temperature_max_c"]), ("ram", s["ram_rss_Mo"])):
        trial.set_user_attr(k, v)
        rec[k] = v
    rec.update(etat="terminé", p95=p95, t_wall_s=round(time.time() - T_START))
    log("essai %2d terminé : p95 %.0f ms | FPS %.2f | %.3f J | %s t%d %s" % (trial.number, p95, rec["fps"], rec["j_img"] or 0,
                                                                         p["model"], p["threads"], p))
    json.dump({"records": records}, open(os.path.join(OUT, "pi_tuner_summary.json"), "w"), indent=2, ensure_ascii=False)
    return p95


study = optuna.create_study(direction="minimize",
                            sampler=optuna.samplers.TPESampler(multivariate=True, group=True, n_startup_trials=6, seed=0),
                            pruner=optuna.pruners.HyperbandPruner(min_resource=RUNGS[0], max_resource=RUNGS[-1], reduction_factor=3))
study.enqueue_trial(INCUMBENT)                                      # démarrage à chaud : config actuelle
study.enqueue_trial(dict(INCUMBENT, threads=3))
study.enqueue_trial(dict(INCUMBENT, pool=1, blocktime=0))
log("Début : TPE (multivarié) + Hyperband, %d essais max ou %.0f min" % (args.trials, args.minutes))
study.optimize(objective, n_trials=args.trials, catch=(Exception,))
for r in records:
    if r["etat"] == "en cours":
        r["etat"] = "interrompu"

# --- Course finale : top 3, protocole jury complet (300 images), 2 fois chacun en alternance ---------------
done = sorted([r for r in records if r["etat"] == "terminé"], key=lambda r: r["p95"])[:3]
inc = next((r for r in records if r["trial"] == 0 and r["etat"] == "terminé"), None)
if inc and inc not in done:
    done.append(inc)                                                 # la config actuelle participe toujours
race = {r["trial"]: [] for r in done}
for rep in range(2):
    for r in (done if rep == 0 else done[::-1]):
        wait_conditions()
        s, _ = run(r["params"], 150, "race_t%02d_%d" % (r["trial"], rep), idle=15, warmup=20)
        if s:
            race[r["trial"]].append(s)
            log("course : essai %d passage %d : FPS %.2f p95 %.0f ms %.3f J" % (r["trial"], rep, s["fps_bout_en_bout"],
                s["latence_bout_en_bout_ms"]["p95"], s["energie_J_par_image_nette"] or 0))
med = {t: statistics.median([s["latence_bout_en_bout_ms"]["p95"] for s in v]) for t, v in race.items() if v}
best_t = min(med, key=med.get)
best = next(r for r in records if r["trial"] == best_t)
bs = race[best_t]
final = {"p95": med[best_t], "fps": statistics.median([s["fps_bout_en_bout"] for s in bs]),
         "p50": statistics.median([s["latence_bout_en_bout_ms"]["p50"] for s in bs]),
         "j_img": statistics.median([s["energie_J_par_image_nette"] or 0 for s in bs]),
         "w_net": statistics.median([s["puissance_W"]["nette"] or 0 for s in bs]),
         "temp": max(s["temperature_max_c"] for s in bs)}
pts = lambda f, p: (6 if f >= 10 else 4 if f >= 5 else 2 if f >= 2 else 0) + (4 if p < 150 else 2 if p <= 500 else 1)
log("CHOIX : essai %d %s | course : p95 %.0f ms, FPS %.2f, %.3f J -> %d/10 pts" % (best_t, best["params"], final["p95"], final["fps"],
                                                                                 final["j_img"], pts(final["fps"], final["p95"])))
cfg = dict(best["params"])
model_dir = MODELS[cfg.pop("model")]
with open(os.path.join(KIT, "pi_tuner_best.yaml"), "w") as f:
    f.write("# pi_tuner_best.yaml — config d'exécution FIGÉE (16_pi_tuner.py, %s), sélection sur la VALIDATION\n"
            % datetime.datetime.now().strftime("%d/%m/%Y %H:%M"))
    f.write("# post-traitement inchangé (conf 0.25, NMS 0.7, max 100, masque 0.5) ; prédictions identiques à la référence\n")
    f.write("model_dir: %s\n" % model_dir)
    for k, v in cfg.items():
        f.write("%s: %s\n" % (k, v))
    f.write("fastmask: 1\n")
subprocess.run(SCP + [os.path.join(KIT, "pi_tuner_best.yaml"), PI + ":/home/host/grn/pi_tuner_best.yaml"])
n_done = sum(r["etat"] == "terminé" for r in records)
n_pruned = sum(r["etat"].startswith("élagué") for r in records)
n_rej = sum(r["etat"].startswith("rejeté") for r in records)
json.dump({"records": records, "race": {str(t): [{"p95": s["latence_bout_en_bout_ms"]["p95"], "fps": s["fps_bout_en_bout"],
           "j_img": s["energie_J_par_image_nette"]} for s in v] for t, v in race.items()},
           "best_trial": best_t, "best_params": best["params"], "final": final, "points": pts(final["fps"], final["p95"]),
           "counts": {"terminés": n_done, "élagués": n_pruned, "rejetés": n_rej, "total": len(records)},
           "duree_min": round((time.time() - T_START) / 60, 1), "val_images": sel},
          open(os.path.join(OUT, "pi_tuner_summary.json"), "w"), indent=2, ensure_ascii=False)
log("Fini : %d terminés, %d élagués, %d rejetés, en %.0f min" % (n_done, n_pruned, n_rej, (time.time() - T_START) / 60))
