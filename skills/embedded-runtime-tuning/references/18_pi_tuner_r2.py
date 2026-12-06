# -*- coding: utf-8 -*-
"""
18_pi_tuner_r2.py — Tuner Raspberry Pi, TOUR 2 : optimisation bayésienne MULTI-OBJECTIF SOUS CONTRAINTES,
démarrée avec l'historique du tour 1 (16_pi_tuner.py).

  - MOTPE (TPE multi-objectif, Ozaki et al., JAIR 2022) : Optuna TPESampler(multivariate=True, group=True,
    constraints_func=...), objectifs : minimiser l'énergie (J/image, principal) et maximiser les FPS ;
  - contraintes (faisable si <= 0) : FPS >= 10,3 et p95 <= 145 ms (marges sur les seuils jury), prédictions
    identiques à la référence (mêmes objets/classes, masques IoU >= 0,98), aucun bridage ;
  - démarrage à chaud : tous les essais terminés + la course finale du tour 1 sont réinjectés
    (study.add_trials) avec ces nouveaux objectifs ; la config actuelle est remise en file en premier ;
  - palier de tri rapide : 30 images ; arrêt si p95 > 160 ms ou FPS < 0,9 x FPS de la config actuelle ;
    les survivants passent à 150 images ;
  - course finale : les 3 meilleurs points FAISABLES du front de Pareto (+ la config actuelle), protocole jury
    (300 images de validation, chauffe, repos), 2 passages en alternance ; choix = J/image min sous contraintes, puis FPS max.
Nouvelles dimensions : attente OpenMP (OMP_WAIT_POLICY), affinité CPU (taskset), économie d'énergie NCNN
(set_cpu_powersave), threads OpenCV, allocateur local, lightmode, bf16, GPU Vulkan, modèles INT8 si présents,
fréquence max / gouverneur CPU SEULEMENT si l'équipe les a rendus modifiables (jamais de sudo ici).
Règles : 640x640, bout en bout, images de VALIDATION, pas de cache, seuils de post-traitement inchangés.
Usage :  python work/scripts/18_pi_tuner_r2.py [--trials 30] [--minutes 35]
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
from optuna.distributions import CategoricalDistribution, IntDistribution

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT = os.path.join(WORK, "pi_a_copier")
OUT = os.path.join(WORK, "runs_pi_tuner_r2")
R1 = os.path.join(WORK, "runs_pi_tuner", "pi_tuner_summary.json")
PI = "host@10.123.72.142"
KEY = os.path.expanduser("~/.ssh/id_ed25519_pi")
SSH = ["ssh", "-n", "-i", KEY, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", PI]
SCP = ["scp", "-q", "-i", KEY]
ap = argparse.ArgumentParser()
ap.add_argument("--trials", type=int, default=30)
ap.add_argument("--minutes", type=float, default=35)
args = ap.parse_args()
os.makedirs(OUT, exist_ok=True)
LOGF = open(os.path.join(OUT, "pi_tuner_r2.log"), "a")
T0 = time.time()
P95_MAX, FPS_MIN, SCREEN_N, FULL_N, RACE_N = 145.0, 10.3, 30, 150, 300


def log(*a):
    m = "%s %s" % (datetime.datetime.now().strftime("%H:%M:%S"), " ".join(str(x) for x in a))
    print(m, flush=True)
    LOGF.write(m + "\n"); LOGF.flush()


def ssh(cmd, timeout=1200):
    return subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=timeout).stdout


# --- Images de validation (300, graine 42) ------------------------------------------------------------
VAL = os.path.join(WORK, "data", "balanced", "val", "images")
sel = sorted(random.Random(42).sample(sorted(os.listdir(VAL)), RACE_N))
vdir = os.path.join(KIT, "images_val300")
if not os.path.isdir(vdir) or sorted(os.listdir(vdir)) != sel:
    shutil.rmtree(vdir, ignore_errors=True)
    os.makedirs(vdir)
    for f in sel:
        shutil.copy2(os.path.join(VAL, f), vdir)
subprocess.run(["rsync", "-a", "--delete", "-e", "ssh -i " + KEY, vdir + "/", PI + ":/home/host/grn/images_val300/"], check=True)
subprocess.run(SCP + [os.path.join(KIT, "bench_pi.py"), PI + ":/home/host/grn/bench_pi.py"], check=True)

# --- Ce qui est disponible sur la Pi ------------------------------------------------------------------------
MODELS = {"yolo26n_fp16": "model_ncnn_yolo26", "yolo11n_fp16": "model_ncnn"}
# INT8 exclu : évalué par 17_pi_int8.py (perte de mAP val 0,024 > 0,01 et plus lent que FP16 sur la Pi)
gpu = "1" in ssh("~/grn/venv/bin/python -c 'import ncnn; print(int(ncnn.get_gpu_count() > 0))' 2>/dev/null")
freq_ok = "ok" in ssh("test -w /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq && "
                      "test -w /sys/devices/system/cpu/cpufreq/policy0/scaling_governor && echo ok")
log("Modèles :", MODELS, "| GPU Vulkan :", gpu, "| fréquence CPU modifiable :", freq_ok)

DIST = {"model": CategoricalDistribution(list(MODELS)), "threads": IntDistribution(1, 4),
        "fp16_arith": CategoricalDistribution([0, 1]), "packing": CategoricalDistribution([0, 1]),
        "winograd": CategoricalDistribution([0, 1]), "sgemm": CategoricalDistribution([0, 1]),
        "lightmode": CategoricalDistribution([0, 1]), "pool": CategoricalDistribution([0, 1]),
        "local_pool": CategoricalDistribution([1]), "bf16": CategoricalDistribution([0, 1]),
        "blocktime": CategoricalDistribution([0, 1, 5, 20]), "cv_threads": CategoricalDistribution([-1, 0, 1, 2]),
        "omp_wait": CategoricalDistribution(["defaut", "passive", "active"]),
        "affinity": CategoricalDistribution(["tous", "c123"]), "powersave": CategoricalDistribution([0, 2]),
        "vulkan": CategoricalDistribution([0, 1] if gpu else [0])}
if freq_ok:
    DIST["max_freq"] = CategoricalDistribution([1800000, 2000000, 2200000, 2400000])
    DIST["governor"] = CategoricalDistribution(["ondemand", "performance", "schedutil"])
BEST1 = {"model": "yolo26n_fp16", "threads": 4, "fp16_arith": 1, "packing": 1, "winograd": 0, "sgemm": 0, "lightmode": 1,
         "pool": 0, "local_pool": 1, "bf16": 0, "blocktime": 20, "cv_threads": -1, "omp_wait": "defaut", "affinity": "tous",
         "powersave": 0, "vulkan": 0}
if freq_ok:
    BEST1.update(max_freq=2400000, governor="ondemand")


def full(p):
    q = dict(BEST1)
    q.update({k: v for k, v in p.items() if k in DIST})
    return q


def command(p, n, name, idle, warmup, preds):
    env = []
    if p["omp_wait"] != "defaut":
        env.append("OMP_WAIT_POLICY=%s" % p["omp_wait"].upper())
    pre = "GRN_AFFINITY=%s %s %s" % (p["affinity"], " ".join(env), "taskset -c 1-3" if p["affinity"] == "c123" else "")
    freq = ""
    if freq_ok:
        freq = ("for c in /sys/devices/system/cpu/cpufreq/policy*; do echo %s > $c/scaling_governor; "
                "echo %d > $c/scaling_max_freq; done; " % (p["governor"], p["max_freq"]))
    flags = " ".join("--%s %s" % (k, p[k]) for k in ("threads", "fp16_arith", "packing", "winograd", "sgemm", "lightmode",
                                                       "pool", "local_pool", "bf16", "blocktime", "cv_threads", "powersave", "vulkan"))
    sp = "--save_preds /tmp/%s.pkl" % name if preds else ""
    return ("%scd ~/grn && %s ~/grn/venv/bin/python bench_pi.py --model %s --images images_val300 --n %d --idle %s --warmup %d "
            "--fastmask 1 %s %s --name %s --out resultats/pi_tuner_r2/%s > /dev/null 2>&1"
            % (freq, pre, MODELS[p["model"]], n, idle, warmup, flags, sp, name, name))


def run(p, n, name, idle=0, warmup=10, preds=False):
    ssh(command(p, n, name, idle, warmup, preds))
    d = os.path.join(OUT, "raw", name)
    os.makedirs(d, exist_ok=True)
    subprocess.run(SCP + [PI + ":/home/host/grn/resultats/pi_tuner_r2/%s/summary.json" % name, d + "/summary.json"])
    if preds:
        subprocess.run(SCP + [PI + ":/tmp/%s.pkl" % name, d + "/preds.pkl"])
    s = json.load(open(d + "/summary.json")) if os.path.exists(d + "/summary.json") else None
    return s, (d + "/preds.pkl" if preds and os.path.exists(d + "/preds.pkl") else None)


def masks_of(pkl):
    out = {}
    for f, objs in pickle.load(open(pkl, "rb")).items():
        lst = []
        for c, sc, (y0, x0, y1, x1), packed in objs:
            m = np.zeros((640, 640), bool)
            m[y0:y1, x0:x1] = np.unpackbits(packed)[:(y1 - y0) * (x1 - x0)].reshape(y1 - y0, x1 - x0).astype(bool)
            lst.append((c, sc, m))
        out[f] = lst
    return out


def identical(a, b):
    ious = []
    for f in a:
        oa, ob = a[f], b.get(f, [])
        if len(oa) != len(ob) or sorted(o[0] for o in oa) != sorted(o[0] for o in ob):
            return False, 0.0
        for c1, _, m1 in oa:
            ious.append(max(((m1 & m2).sum() / max(1, (m1 | m2).sum()) for c2, _, m2 in ob if c2 == c1), default=0))
    mi = float(np.mean(ious)) if ious else 1.0
    return mi >= 0.98, mi


def wait_ok():
    """Chromium fermé et aucune compilation en cours (build_ncnn_tools.sh) ; sinon on attend, sans rien fermer."""
    while True:
        out = ssh("pgrep -c chromium; pgrep -c -f '[n]inja|[c]c1plus|[c]make' ; vcgencmd get_throttled | cut -d= -f2").split()
        if len(out) >= 2 and out[0] == "0" and out[1] == "0":
            return
        log("Pi occupée (Chromium : %s, compilation : %s) : attente 60 s (on ne ferme rien)" % tuple((out + ["?", "?"])[:2]))
        time.sleep(60)


def restore_freq():
    if freq_ok:
        ssh("for c in /sys/devices/system/cpu/cpufreq/policy*; do echo ondemand > $c/scaling_governor; "
            "cat $c/cpuinfo_max_freq > $c/scaling_max_freq; done")


# --- Pause de la démo, références de prédictions (30 images) par modèle ---------------------------------
log("Démo :", ssh('P=$(pgrep -f "[l]ive/live_server.py"); [ -n "$P" ] && kill -TERM $P && echo arrêtée || echo absente').strip())
REF = {}
for m in MODELS:
    if "int8" in m:
        continue
    wait_ok()
    _, pk = run(full({"model": m, "winograd": 1, "sgemm": 1}), SCREEN_N, "ref_" + m, preds=True)
    REF[m] = masks_of(pk)
wait_ok()
inc, _ = run(BEST1, FULL_N, "incumbent", idle=8)
INC_FPS = inc["fps_bout_en_bout"]
log("Config actuelle (référence) : FPS %.2f p95 %.0f ms %.3f J" % (INC_FPS, inc["latence_bout_en_bout_ms"]["p95"],
                                                                   inc["energie_J_par_image_nette"] or 0))


def constraints(trial):
    return trial.user_attrs.get("constraints", [1.0, 1.0, 1.0, 1.0])


study = optuna.create_study(directions=["minimize", "maximize"],     # J/image (principal), FPS (secondaire)
                            sampler=optuna.samplers.TPESampler(multivariate=True, group=True, n_startup_trials=4, seed=1,
                                                               constraints_func=constraints))
# --- Démarrage à chaud avec l'historique du tour 1 ---------------------------------------------------------
warm = 0
if os.path.exists(R1):
    r1 = json.load(open(R1))
    for r in r1["records"]:
        if r.get("etat") != "terminé" or not r.get("j_img"):
            continue
        p = full(r["params"])
        p["local_pool"], p["bf16"], p["omp_wait"], p["affinity"], p["powersave"], p["vulkan"] = 1, 0, "defaut", "tous", 0, 0
        if p["blocktime"] not in (0, 1, 5, 20):
            p["blocktime"] = 20
        c = [r["p95"] - P95_MAX, FPS_MIN - r["fps"], 0.0, 0.0]
        study.add_trial(optuna.trial.create_trial(params=p, distributions=DIST, values=[r["j_img"], r["fps"]],
                                                  user_attrs={"constraints": c, "source": "tour1", "p95": r["p95"]},
                                                  system_attrs={"constraints": c}))
        warm += 1
log("Démarrage à chaud : %d essais du tour 1 réinjectés" % warm)
study.enqueue_trial(BEST1)
records = []


def objective(trial):
    if time.time() - T0 > args.minutes * 60:
        trial.study.stop()
    p = {k: (trial.suggest_categorical(k, d.choices) if isinstance(d, CategoricalDistribution)
             else trial.suggest_int(k, d.low, d.high)) for k, d in DIST.items()}
    rec = {"trial": trial.number, "params": p, "etat": "en cours"}
    records.append(rec)
    wait_ok()
    s, pk = run(p, SCREEN_N, "t%02d_s" % trial.number, preds=True)
    viol_pred = 0.0
    if s is None:
        rec["etat"] = "échec"
        trial.set_user_attr("constraints", [1e3, 1e3, 1.0, 1.0])
        return 9.99, 0.0
    if "int8" not in p["model"]:
        ok, mi = identical(REF[p["model"]], masks_of(pk))
        rec["iou_ref"] = round(mi, 4)
        viol_pred = 0.0 if ok else 1.0
    p95, fps = s["latence_bout_en_bout_ms"]["p95"], s["fps_bout_en_bout"]
    if viol_pred or p95 > 160 or fps < 0.9 * INC_FPS:
        rec.update(etat="arrêté au tri (30 images)" if not viol_pred else "rejeté (prédictions différentes)", p95=p95, fps=fps)
        trial.set_user_attr("constraints", [p95 - P95_MAX, FPS_MIN - fps, viol_pred, 0.0])
        trial.set_user_attr("p95", p95)
        log("essai %2d %s : p95 %.0f FPS %.2f | %s" % (trial.number, rec["etat"], p95, fps, p))
        return 9.99, fps
    s, _ = run(p, FULL_N, "t%02d_f" % trial.number, idle=8, warmup=5)
    p95, fps, j = s["latence_bout_en_bout_ms"]["p95"], s["fps_bout_en_bout"], s["energie_J_par_image_nette"] or 9.99
    thr = 0.0 if s["throttled_vus"] in ([], ["0x0"]) else 1.0
    rec.update(etat="terminé", p95=p95, fps=fps, j_img=j, w_net=s["puissance_W"]["nette"], temp=s["temperature_max_c"],
               t_wall_s=round(time.time() - T0))
    trial.set_user_attr("constraints", [p95 - P95_MAX, FPS_MIN - fps, 0.0, thr])
    trial.set_user_attr("p95", p95)
    log("essai %2d terminé : FPS %.2f p95 %.0f ms %.3f J %s | %s" % (trial.number, fps, p95, j, "OK" if p95 <= P95_MAX else "p95 trop haut", p))
    json.dump({"records": records}, open(os.path.join(OUT, "pi_tuner_r2_summary.json"), "w"), indent=2, ensure_ascii=False)
    return j, fps


log("Début MOTPE : %d essais max ou %.0f min" % (args.trials, args.minutes))
study.optimize(objective, n_trials=args.trials, catch=(Exception,))
restore_freq()


# --- Hypervolume (point de référence FPS 0, 1,5 J) au fil des essais, front faisable ------------------
def feasible(t):
    c = t.user_attrs.get("constraints", [1])
    return t.values is not None and all(v <= 0 for v in c)


def hv(points):
    pts = sorted([(f, j) for f, j in points if j < 1.5], key=lambda x: -x[0])
    area, best_j = 0.0, 1.5
    for f, j in pts:
        if j < best_j:
            area += f * (best_j - j)
            best_j = j
    return area


hist, pts = [], []
for t in study.trials:
    if feasible(t):
        pts.append((t.values[1], t.values[0]))          # (FPS, J/image)
    hist.append({"trial": t.number, "source": t.user_attrs.get("source", "tour2"), "hv": round(hv(pts), 4)})
F = [t for t in study.trials if feasible(t) and t.user_attrs.get("source") != "tour1"]
front = [t for t in F if not any(o.values[0] <= t.values[0] and o.values[1] >= t.values[1] and
                                 (o.values[0] < t.values[0] or o.values[1] > t.values[1]) for o in F)]
top = sorted(front, key=lambda t: (t.values[0], -t.values[1]))[:3]        # J/image min, puis FPS max
log("Front faisable (tour 2) : %d points ; course finale sur %d + config actuelle" % (len(front), len(top)))

# --- Course finale : protocole jury, 300 images de validation, 2 passages en alternance ---------------
cands = [("t%d" % t.number, full(t.params)) for t in top]
if not any(c[1] == BEST1 for c in cands):
    cands.append(("actuelle", BEST1))
race = {n: [] for n, _ in cands}
for rep in range(2):
    for n, p in (cands if rep == 0 else cands[::-1]):
        wait_ok()
        s, _ = run(p, RACE_N, "race_%s_%d" % (n, rep), idle=15, warmup=20)
        if s and s["throttled_vus"] in ([], ["0x0"]):
            race[n].append(s)
            log("course %s passage %d : FPS %.2f p95 %.0f ms %.3f J" % (n, rep, s["fps_bout_en_bout"],
                s["latence_bout_en_bout_ms"]["p95"], s["energie_J_par_image_nette"] or 0))
restore_freq()
med = {}
for n, v in race.items():
    if v:
        med[n] = {"fps": statistics.median([s["fps_bout_en_bout"] for s in v]),
                  "p95": statistics.median([s["latence_bout_en_bout_ms"]["p95"] for s in v]),
                  "j": statistics.median([s["energie_J_par_image_nette"] or 9 for s in v]),
                  "w": statistics.median([s["puissance_W"]["nette"] or 0 for s in v]),
                  "temp": max(s["temperature_max_c"] for s in v)}
ok = {n: m for n, m in med.items() if m["p95"] <= P95_MAX and m["fps"] >= FPS_MIN} or med
best_n = min(ok, key=lambda n: (ok[n]["j"], -ok[n]["fps"]))          # énergie minimale sous contraintes
best_p = dict(cands)[best_n]
pts_j = lambda m: (6 if m["fps"] >= 10 else 4 if m["fps"] >= 5 else 2 if m["fps"] >= 2 else 0) + \
    (4 if m["p95"] < 150 else 2 if m["p95"] <= 500 else 1)
log("CHOIX : %s %s | FPS %.2f p95 %.0f ms %.3f J -> %d/10 pts" % (best_n, best_p, med[best_n]["fps"], med[best_n]["p95"],
                                                                med[best_n]["j"], pts_j(med[best_n])))
with open(os.path.join(KIT, "pi_tuner_best.yaml"), "w") as f:
    f.write("# pi_tuner_best.yaml — config d'exécution FIGÉE (tour 2, 18_pi_tuner_r2.py, %s), sélection sur la VALIDATION\n"
            % datetime.datetime.now().strftime("%d/%m/%Y %H:%M"))
    f.write("# post-traitement inchangé (conf 0.25, NMS 0.7, max 100, masque 0.5)\n")
    f.write("model_dir: %s\n" % MODELS[best_p["model"]])
    for k, v in best_p.items():
        if k not in ("model",):
            f.write("%s: %s\n" % (k, v))
    f.write("fastmask: 1\n")
subprocess.run(SCP + [os.path.join(KIT, "pi_tuner_best.yaml"), PI + ":/home/host/grn/pi_tuner_best.yaml"])
json.dump({"records": records, "hypervolume": hist, "front": [t.number for t in front],
           "warm_start": warm, "race": med, "best": {"name": best_n, "params": best_p, "mesures": med[best_n], "points": pts_j(med[best_n])},
           "incumbent_r1": {"fps": INC_FPS}, "gpu": gpu, "freq_modifiable": freq_ok, "models": MODELS,
           "duree_min": round((time.time() - T0) / 60, 1),
           "warm_points": [{"fps": t.values[1], "j_img": t.values[0], "p95": t.user_attrs.get("p95")} for t in study.trials
                           if t.user_attrs.get("source") == "tour1"]},
          open(os.path.join(OUT, "pi_tuner_r2_summary.json"), "w"), indent=2, ensure_ascii=False)
log("Fini en %.0f min" % ((time.time() - T0) / 60))
