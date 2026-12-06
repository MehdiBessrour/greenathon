# -*- coding: utf-8 -*-
"""
23_prune_race.py — tour 3 « modèle » : mesures sur la Raspberry Pi 5 des modèles élagués contre le modèle final.
Réglages d'exécution = ~/grn/pi_tuner_best.yaml (transfert des tours 1-3, pas de nouvelle recherche).
Une seule mesure à la fois ; avant chaque mesure : pas d'autre calcul ni Chromium, température < 65 °C (pause si >= 70 °C).
Ordre alterné entre passages (A B C puis C B A) pour neutraliser la dérive thermique. VALIDATION uniquement.
Usage : python 23_prune_race.py --models model_final model_p20 --n 300 --passes 2 --tag course
"""
import argparse
import datetime
import json
import os
import statistics
import subprocess
import time

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PI = "host@10.123.72.142"
KEY = os.path.expanduser("~/.ssh/id_ed25519_pi")
SSH = ["ssh", "-n", "-i", KEY, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", PI]
SCP = ["scp", "-q", "-i", KEY]
ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--passes", type=int, default=2)
ap.add_argument("--tag", default="course")
a = ap.parse_args()
OUT = os.path.join(WORK, "runs_prune", "pi_" + a.tag)
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "log.txt"), "a")


def log(*x):
    m = "%s %s" % (datetime.datetime.now().strftime("%H:%M:%S"), " ".join(str(v) for v in x))
    print(m, flush=True)
    LOG.write(m + "\n"); LOG.flush()


def ssh(cmd, timeout=1200):
    return subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=timeout).stdout


def ready():
    while True:
        o = ssh("pgrep -c chromium; pgrep -c -f '[b]ench_pi.py|[l]ive_server.py|[t]uner'; vcgencmd measure_temp").split()
        t = float(o[2].split("=")[1].split("'")[0]) if len(o) > 2 else 99
        if o[:2] == ["0", "0"] and t < 65:
            return t
        log("attente (Chromium %s, autre calcul %s, %.1f °C)" % (o[0] if o else "?", o[1] if len(o) > 1 else "?", t))
        time.sleep(20)


cfg = ssh("cat ~/grn/pi_tuner_best.yaml")
aff = [l.split(":")[1].strip() for l in cfg.splitlines() if l.startswith("affinity:")]
ompw = [l.split(":")[1].strip() for l in cfg.splitlines() if l.startswith("omp_wait:")]
env = "GRN_AFFINITY=%s" % (aff[0] if aff else "tous")
if ompw and ompw[0] != "defaut":
    env += " OMP_WAIT_POLICY=%s" % ompw[0].upper()
pre = "taskset -c 1-3" if aff and aff[0] == "c123" else ""
log("réglages :", cfg.replace("\n", " | "))
res = {m: [] for m in a.models}
for p in range(a.passes):
    order = a.models if p % 2 == 0 else list(reversed(a.models))
    for m in order:
        t0 = ready()
        name = "r3m_%s_%s_%d" % (a.tag, m, p)
        ssh("cd ~/grn && %s %s ~/grn/venv/bin/python bench_pi.py --model %s --images images_val300 --threads 4 --n %d --idle 20 "
            "--warmup 20 --fastmask 1 --config pi_tuner_best.yaml --name %s --out resultats/r3m/%s > /dev/null 2>&1"
            % (env, pre, m, a.n, name, name))
        d = os.path.join(OUT, name)
        os.makedirs(d, exist_ok=True)
        subprocess.run(SCP + [PI + ":/home/host/grn/resultats/r3m/%s/summary.json" % name, d + "/summary.json"])
        s = json.load(open(d + "/summary.json"))
        r = {"passage": p, "fps": s["fps_bout_en_bout"], "p95": s["latence_bout_en_bout_ms"]["p95"],
             "p50": s["latence_bout_en_bout_ms"]["p50"], "reseau_p50": s["latence_reseau_ms"]["p50"],
             "j_img": s["energie_J_par_image_nette"], "w_net": s["puissance_W"]["nette"], "temp_max": s["temperature_max_c"],
             "temp_depart": t0, "throttled": s["throttled_vus"], "taille_Mo": s["taille_modele_Mo"]}
        res[m].append(r)
        log(m, "passage", p, json.dumps(r, ensure_ascii=False))
summ = {}
for m, rs in res.items():
    summ[m] = {k: round(statistics.median([r[k] for r in rs]), 4) for k in ("fps", "p95", "p50", "reseau_p50", "j_img", "w_net", "temp_max")}
    summ[m]["mesures"] = rs
json.dump({"tag": a.tag, "n": a.n, "passes": a.passes, "reglages": cfg, "resultats": summ}, open(os.path.join(OUT, "summary.json"), "w"),
          indent=1, ensure_ascii=False)
for m in a.models:
    log("MÉDIANE", m, {k: v for k, v in summ[m].items() if k != "mesures"})
