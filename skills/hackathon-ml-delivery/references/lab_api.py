# -*- coding: utf-8 -*-
"""
lab_api.py — « Lab API » de l'agent scientifique (P6). Tourne sur le PC, en local (127.0.0.1:8787).

Rôle : faire le lien entre le tableau de bord, n8n (orchestrateur) et la Raspberry Pi, en RÉUTILISANT nos scripts
(bench_pi.py sur la Pi par SSH, évaluation COCO, ablation, Pareto). n8n n'a jamais la clé SSH : il appelle ces routes.

Routes pour le tableau de bord :
  GET  /api/status            état de l'agent (Prêt, En cours, Refroidissement, Terminé, Échec, Annulé), progression, journal
  POST /api/start             lance une campagne (via le webhook n8n s'il répond, sinon orchestrateur Python intégré)
  POST /api/stop              annulation propre (la mesure en cours se termine ou est arrêtée, puis on s'arrête)
  GET  /api/export            résultats complets (JSON)
Routes pour n8n (même machine) :
  GET  /api/health            santé de la Pi : connexion, température, RAM libre, bridage, sous-tension, charge, verrou
  POST /api/plan              configurations à mesurer (moteurs/précisions réellement disponibles, threads, répétitions)
  POST /api/run               UNE mesure réelle sur la Pi (verrou, délai max, arrêt si >= 80 °C)
  POST /api/accuracy          mAP50-95 masques sur la VALIDATION d'un couple modèle/format (prédictions faites sur la Pi)
  POST /api/analyze           statistiques, ablations, front de Pareto, fichiers d'export dans automation/
  GET  /api/should_continue   faux si l'utilisateur a cliqué Arrêter
  POST /api/log               ajoute une ligne au journal de l'agent
Règles : 640x640, batch 1, mesures réelles uniquement (valeurs absentes = null), une seule mesure à la fois sur la Pi,
jamais de modification de fréquence/tension/config système, validation pour choisir, test jamais utilisé ici.
Usage :  python work/automation/lab_api.py        (puis ouvrir dashboard/tuner.html)
"""
import contextlib
import datetime
import hashlib
import http.server
import io
import json
import os
import pickle
import re
import socketserver
import statistics
import subprocess
import threading
import time
import urllib.request
import uuid

import numpy as np

AUTO = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(AUTO)
KIT = os.path.join(WORK, "pi_a_copier")
PI = "host@10.123.72.142"
KEY = os.path.expanduser("~/.ssh/id_ed25519_pi")
SSH = ["ssh", "-n", "-i", KEY, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", PI]
SCP = ["scp", "-q", "-i", KEY]
N8N_WEBHOOK = "http://127.0.0.1:5678/webhook/greenathon-lab"
PORT = 8787
T_COOL, T_STOP = 70.0, 80.0

# Moteurs / précisions mesurables (fichiers réellement présents sur la Pi ; vérifié par /api/plan)
CANDIDATES = [
    {"id": "final_ncnn_fp16", "famille": "YOLO11n-seg final (SAM 2 copier-coller, 120 ep.)", "run": "final_sam2cp_e120", "moteur": "ncnn", "precision": "FP16", "dir": "model_final"},
    {"id": "yolo26n_ncnn_fp16", "famille": "YOLO26n-seg", "run": "yolo26n_s0", "moteur": "ncnn", "precision": "FP16", "dir": "model_ncnn_yolo26"},
    {"id": "yolo11n_ncnn_fp16", "famille": "YOLO11n-seg", "run": "baseline_s0", "moteur": "ncnn", "precision": "FP16", "dir": "model_ncnn"},
    {"id": "yolo11n_ncnn_fp32", "famille": "YOLO11n-seg", "run": "baseline_s0", "moteur": "ncnn", "precision": "FP32", "dir": "model_ncnn_fp32"},
    {"id": "yolo11n_onnx_fp32", "famille": "YOLO11n-seg", "run": "baseline_s0", "moteur": "onnx", "precision": "FP32", "dir": "model_onnx_fp32.onnx"},
    {"id": "yolo11n_onnx_int8", "famille": "YOLO11n-seg", "run": "baseline_s0", "moteur": "onnx", "precision": "INT8", "dir": "model_onnx_int8.onnx"},
    {"id": "yolo26n_ncnn_int8", "famille": "YOLO26n-seg", "run": "yolo26n_s0", "moteur": "ncnn", "precision": "INT8", "dir": "model_ncnn_yolo26_int8"},
]
DEFAULT_CFG = {"image_size": 640, "batch_size": 1, "warmup_iterations": 5, "images_per_run": 30, "repetitions": 3,
               "engines": ["onnx", "ncnn"], "threads": [2, 4], "budget_minutes": 30}

lock = threading.Lock()            # verrou « une seule mesure à la fois sur la Pi »
state_lock = threading.Lock()
STATE = {"status": "Prêt", "experiment_id": None, "mode": None, "progress": [0, 0], "current": None,
         "cancel": False, "started": None, "ended": None, "logs": [], "results": [], "accuracy": {}, "analysis": None,
         "config": None}


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg, level="info"):
    with state_lock:
        STATE["logs"].append({"t": now(), "niveau": level, "msg": msg})
        STATE["logs"] = STATE["logs"][-400:]
    print(now(), msg, flush=True)


def save_state():
    if not STATE["experiment_id"]:
        return
    d = os.path.join(AUTO, "experiments", STATE["experiment_id"])
    os.makedirs(d, exist_ok=True)
    with state_lock:
        json.dump(STATE, open(os.path.join(d, "experiment.json"), "w"), indent=2, ensure_ascii=False, default=str)


def ssh(cmd, timeout=60):
    try:
        r = subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout
    except subprocess.TimeoutExpired:
        return 124, ""


# ---------------------------------------------------------------------------------------------------------
_SIM = {"t": 0.0, "v": None}


def pi_simulation():
    """Mode simulation drone (Live Monitor) actif sur la Pi ? (verrou de l'appareil ; résultat gardé 10 s en cache)"""
    if time.time() - _SIM["t"] > 10:
        rc, out = ssh("[ -f /tmp/grn_simulation.lock ] && pgrep -f '[l]ive/live_server.py' >/dev/null && echo SIM=1 || echo SIM=0", timeout=8)
        _SIM.update(t=time.time(), v=("SIM=1" in out) if rc == 0 else None)
    return _SIM["v"]


def health():
    """Santé réelle de la Pi (rien n'est inventé : null si non mesuré)."""
    rc, out = ssh("vcgencmd measure_temp; vcgencmd get_throttled; vcgencmd measure_clock arm; "
                  "grep MemAvailable /proc/meminfo; cut -d' ' -f1 /proc/loadavg; pgrep -c chromium; "
                  "pgrep -c -f '[b]ench_pi.py'; "
                  "( [ -f /tmp/grn_simulation.lock ] && pgrep -f '[l]ive/live_server.py' >/dev/null && echo SIM=1 || echo SIM=0 ); "
                  "cat /sys/devices/platform/cooling_fan/hwmon/*/fan1_input 2>/dev/null || echo na",
                  timeout=20)
    if rc != 0:
        return {"connexion": False, "ok": False, "raison": "Pi injoignable en SSH"}
    v = out.split("\n")
    g = lambda pat, s: (re.search(pat, s).group(1) if re.search(pat, s) else None)
    temp = float(g(r"temp=([\d.]+)", out)) if g(r"temp=([\d.]+)", out) else None
    thr = g(r"throttled=(0x[0-9a-fA-F]+)", out)
    thr_i = int(thr, 16) if thr else None
    mhz = int(g(r"frequency\(0\)=(\d+)", out)) / 1e6 if g(r"frequency\(0\)=(\d+)", out) else None
    ram = int(g(r"MemAvailable:\s+(\d+)", out)) / 1024 if g(r"MemAvailable:\s+(\d+)", out) else None
    sim = "SIM=1" in out                 # verrou de l'appareil posé par live_server.py pendant la simulation drone
    v = [x for x in v if not x.startswith("SIM=")]
    tail = [x for x in v if x.strip()][-4:]
    load, chrom, bench, fan = (tail + [None] * 4)[:4]
    h = {"connexion": True, "temp_c": temp, "throttled": thr,
         "bridage_actif": bool(thr_i & 0x6) if thr_i is not None else None,
         "sous_tension": bool(thr_i & 0x1) if thr_i is not None else None,
         "cpu_mhz": round(mhz) if mhz else None, "ram_libre_mo": round(ram) if ram else None,
         "charge_1min": float(load) if load else None, "chromium": int(chrom or 0), "mesure_en_cours_sur_pi": int(bench or 0),
         "simulation_en_cours": sim,
         "ventilateur_tr_min": int(fan) if fan and fan.isdigit() else None, "verrou_pc": lock.locked()}
    reasons = []
    if h["sous_tension"] or h["bridage_actif"]:
        reasons.append("bridage ou sous-tension actif")
    if temp is not None and temp >= T_COOL:
        reasons.append("température %.1f °C >= %.0f °C : refroidissement" % (temp, T_COOL))
    if h["chromium"]:
        reasons.append("Chromium ouvert sur la Pi")
    if h["mesure_en_cours_sur_pi"]:
        reasons.append("une autre mesure tourne déjà sur la Pi (tuner ?)")
    if sim:
        reasons.append("simulation drone en cours (Live Monitor) : une seule inférence à la fois, mesure reportée")
    h["ok"] = not reasons
    h["raison"] = "; ".join(reasons) or "OK"
    h["action"] = "refroidir" if (temp is not None and temp >= T_COOL and len(reasons) == 1) else ("attendre" if reasons else "go")
    return h


def plan(cfg):
    """Configurations réellement mesurables (fichiers présents sur la Pi), identiques pour tous : mêmes images."""
    rc, out = ssh("cd ~/grn && ls -d model_* 2>/dev/null")
    present = set(out.split())
    configs = []
    for c in CANDIDATES:
        if c["moteur"] not in cfg["engines"] or c["dir"] not in present:
            continue
        for th in cfg["threads"]:
            for rep in range(cfg["repetitions"]):
                configs.append(dict(c, threads=th, rep=rep, warmup=cfg["warmup_iterations"], n=cfg["images_per_run"],
                                    imgsz=cfg["image_size"], batch=cfg["batch_size"]))
    # ordre entrelacé (répétition 0 de tout, puis 1, puis 2) : le bruit thermique se répartit équitablement
    configs.sort(key=lambda c: (c["rep"], c["id"], c["threads"]))
    return {"configs": configs, "models_on_pi": sorted(present), "n": len(configs)}


def run_one(c, exp_id):
    """Une mesure réelle (bench_pi.py sur la Pi). Latence locale uniquement (SSH et n8n non comptés)."""
    if not lock.acquire(timeout=900):
        return {"ok": False, "erreur": "verrou de la Pi occupé"}
    try:
        # verrou partagé avec les autres outils : on attend qu'aucune autre mesure ne tourne sur la Pi (max 20 min)
        for _ in range(80):
            h = health()
            if h.get("connexion") and not h.get("mesure_en_cours_sur_pi") and not h.get("chromium") and not h.get("simulation_en_cours"):
                break
            time.sleep(15)
        else:
            return {"ok": False, "erreur": "Pi occupée (autre mesure, Chromium ou simulation drone) depuis plus de 20 min"}
        name = "lab_%s_%s_t%d_r%d" % (exp_id[:8], c["id"], c["threads"], c["rep"])
        tuned = "--winograd 0 --sgemm 0" if c["moteur"] == "ncnn" and c["precision"] != "INT8" else ""
        prec = "--fp16 0" if c["precision"] == "FP32" else ""
        cmd = ("cd ~/grn && timeout 600 ~/grn/venv/bin/python bench_pi.py --model %s --images images_val300 --n %d "
               "--warmup %d --idle 8 --threads %d --fastmask 1 %s %s --name %s --out resultats/lab/%s > /dev/null 2>&1; echo rc=$?"
               % (c["dir"], c["n"], c["warmup"], c["threads"], tuned, prec, name, name))
        stop_watch = threading.Event()
        killed = {"v": False}

        def watchdog():                                   # arrêt de sécurité si >= 80 °C pendant la mesure
            while not stop_watch.wait(5):
                _, o = ssh("vcgencmd measure_temp", timeout=10)
                m = re.search(r"temp=([\d.]+)", o)
                if m and float(m.group(1)) >= T_STOP:
                    ssh("pkill -TERM -f '[b]ench_pi.py --model %s'" % c["dir"])
                    killed["v"] = True
                    log("ARRÊT DE SÉCURITÉ : %.1f °C pendant %s" % (float(m.group(1)), name), "erreur")
                    return
        w = threading.Thread(target=watchdog, daemon=True)
        w.start()
        t0 = time.time()
        rc, out = ssh(cmd, timeout=700)
        stop_watch.set()
        d = os.path.join(AUTO, "experiments", exp_id, "raw", name)
        os.makedirs(d, exist_ok=True)
        subprocess.run(SCP + [PI + ":/home/host/grn/resultats/lab/%s/summary.json" % name, d + "/summary.json"])
        subprocess.run(SCP + [PI + ":/home/host/grn/resultats/lab/%s/latences.csv" % name, d + "/latences.csv"])
        if killed["v"] or not os.path.exists(d + "/summary.json"):
            return {"ok": False, "erreur": "arrêt de sécurité (température)" if killed["v"] else "mesure échouée (%s)" % out.strip()}
        s = json.load(open(d + "/summary.json"))
        lat = [float(l.split(",")[2]) for l in open(d + "/latences.csv").read().splitlines()[1:]]
        e = s["latence_bout_en_bout_ms"]
        res = {"ok": True, "config": c, "nom": name, "debut": datetime.datetime.fromtimestamp(t0).isoformat(), "fin": now(),
               "fps": s["fps_bout_en_bout"], "lat_moyenne_ms": e["moyenne"], "lat_p50_ms": e["p50"], "lat_p95_ms": e["p95"],
               "lat_min_ms": round(min(lat), 1) if lat else None, "lat_max_ms": round(max(lat), 1) if lat else None,
               "lat_reseau_p50_ms": s["latence_reseau_ms"]["p50"], "ram_pic_mo": s["ram_rss_Mo"],
               "temp_max_c": s["temperature_max_c"], "throttled": s["throttled_vus"],
               "puissance_nette_w": s["puissance_W"]["nette"], "puissance_repos_w": s["puissance_W"]["repos"],
               "source_puissance": s["puissance_W"]["source"], "j_par_image": s["energie_J_par_image_nette"],
               "fps_par_watt": s["fps_par_watt_net"], "taille_modele_mo": s["taille_modele_Mo"],
               "latences_brutes_ms": lat}
        # stabilité : coefficient de variation de la latence
        if lat and len(lat) > 5:
            res["cv_latence"] = round(statistics.pstdev(lat) / statistics.mean(lat), 3)
        return res
    finally:
        lock.release()


def accuracy(model_dir, n=100):
    """mAP50-95 MASQUES (pas boîtes) sur n images de VALIDATION, prédictions faites sur la Pi (même décodage)."""
    from pycocotools import mask as mu
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import cv2
    if not lock.acquire(timeout=900):
        return None
    try:
        for _ in range(80):
            h = health()
            if h.get("connexion") and not h.get("mesure_en_cours_sur_pi") and not h.get("simulation_en_cours"):
                break
            time.sleep(15)
        name = "lab_acc_" + model_dir.replace(".", "_")
        extra = "--winograd 0 --sgemm 0" if not model_dir.endswith(".onnx") else ""
        ssh("cd ~/grn && timeout 600 ~/grn/venv/bin/python bench_pi.py --model %s --images images_val300 --n %d --warmup 2 "
            "--idle 0 --threads 4 --fastmask 1 %s %s --save_preds /tmp/%s.pkl --name %s --out resultats/lab/%s > /dev/null 2>&1"
            % (model_dir, n, extra, "--fp16 0" if "fp32" in model_dir else "", name, name, name), timeout=700)
        loc = os.path.join(AUTO, "accuracy_%s.pkl" % name)
        subprocess.run(SCP + [PI + ":/tmp/%s.pkl" % name, loc])
    finally:
        lock.release()
    if not os.path.exists(loc):
        return None
    preds = pickle.load(open(loc, "rb"))
    VAL = os.path.join(WORK, "data", "balanced", "val")
    files = sorted(preds)
    gt = {"images": [], "annotations": [], "categories": [{"id": i + 1, "name": str(i)} for i in range(7)]}
    fid, aid = {}, 1
    for i, f in enumerate(files, 1):
        fid[f] = i
        gt["images"].append({"id": i, "file_name": f, "width": 640, "height": 640})
        for l in open(os.path.join(VAL, "labels", f.rsplit(".", 1)[0] + ".txt")):
            v = l.split()
            if v:
                pts = np.array([float(x) for x in v[1:]]).reshape(-1, 2) * 640
                mk = np.zeros((640, 640), np.uint8)
                cv2.fillPoly(mk, [np.round(pts).astype(np.int32)], 1)
                gt["annotations"].append({"id": aid, "image_id": i, "category_id": int(v[0]) + 1, "iscrowd": 0,
                                          "segmentation": [pts.flatten().tolist()], "area": float(mk.sum()),
                                          "bbox": list(cv2.boundingRect(np.round(pts).astype(np.int32)))})
                aid += 1
    out = []
    for f, objs in preds.items():
        for c, s, (y0, x0, y1, x1), packed in objs:
            mk = np.zeros((640, 640), np.uint8)
            mk[y0:y1, x0:x1] = np.unpackbits(packed)[:(y1 - y0) * (x1 - x0)].reshape(y1 - y0, x1 - x0)
            r = mu.encode(np.asfortranarray(mk))
            r["counts"] = r["counts"].decode()
            out.append({"image_id": fid[f], "category_id": c + 1, "segmentation": r, "score": s})
    gp = os.path.join(AUTO, "gt_%s.json" % name)
    json.dump(gt, open(gp, "w"))
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO(gp)
        ev = COCOeval(cg, cg.loadRes(out), "segm") if out else None
        if ev:
            ev.evaluate(); ev.accumulate(); ev.summarize()
    return {"mask_mAP50_95_val": float(ev.stats[0]) if ev else 0.0, "mask_mAP50_val": float(ev.stats[1]) if ev else 0.0,
            "images_val": len(files), "source": "prédictions Pi, conf 0.25 (protocole embarqué)"}


# ---------------------------------------------------------------------------------------------------------
def analyze(exp_id):
    """Statistiques, ablations et front de Pareto à partir des mesures RÉELLES ; écrit les fichiers d'export."""
    with state_lock:
        res = [r for r in STATE["results"] if r.get("ok")]
        acc = dict(STATE["accuracy"])
    groups = {}
    for r in res:
        k = (r["config"]["id"], r["config"]["threads"])
        groups.setdefault(k, []).append(r)
    rows = []
    for (cid, th), rs in groups.items():
        c = rs[0]["config"]
        f = lambda key: [x[key] for x in rs if x.get(key) is not None]
        agg = lambda key, fn=statistics.median: (round(fn(f(key)), 4) if f(key) else None)
        a = acc.get(c["dir"]) or {}
        rows.append({"config": cid, "famille": c["famille"], "moteur": c["moteur"], "precision": c["precision"], "threads": th,
                     "repetitions": len(rs), "fps_mediane": agg("fps"), "fps_ecart_type": agg("fps", statistics.pstdev),
                     "p50_ms": agg("lat_p50_ms"), "p95_ms_mediane": agg("lat_p95_ms"),
                     "p95_ms_ecart_type": agg("lat_p95_ms", statistics.pstdev),
                     "lat_min_ms": min(f("lat_min_ms")) if f("lat_min_ms") else None,
                     "lat_max_ms": max(f("lat_max_ms")) if f("lat_max_ms") else None,
                     "j_par_image": agg("j_par_image"), "fps_par_watt": agg("fps_par_watt"),
                     "puissance_nette_w": agg("puissance_nette_w"), "temp_max_c": max(f("temp_max_c")) if f("temp_max_c") else None,
                     "ram_pic_mo": max(f("ram_pic_mo")) if f("ram_pic_mo") else None, "taille_modele_mo": rs[0]["taille_modele_mo"],
                     "mask_mAP50_95_val": a.get("mask_mAP50_95_val")})
    # Pareto à 3 objectifs (max mAP, min p95, min J) — 2 objectifs si l'énergie manque
    have_e = all(r["j_par_image"] is not None for r in rows) and rows
    def dom(a, b):
        ka = [-(a["mask_mAP50_95_val"] or 0), a["p95_ms_mediane"]] + ([a["j_par_image"]] if have_e else [])
        kb = [-(b["mask_mAP50_95_val"] or 0), b["p95_ms_mediane"]] + ([b["j_par_image"]] if have_e else [])
        return all(x <= y for x, y in zip(ka, kb)) and any(x < y for x, y in zip(ka, kb))
    for r in rows:
        r["pareto"] = not any(dom(o, r) for o in rows if o is not r)
    front = [r for r in rows if r["pareto"]]
    rec = {}
    if front:
        rec["plus_rapide"] = min(front, key=lambda r: r["p95_ms_mediane"])["config_label"] if False else None
        lab = lambda r: "%s · %d threads" % (r["config"], r["threads"])
        rec["plus_rapide"] = lab(min(front, key=lambda r: r["p95_ms_mediane"]))
        rec["plus_precise"] = lab(max(front, key=lambda r: r["mask_mAP50_95_val"] or 0))
        if have_e:
            rec["plus_econome"] = lab(min(front, key=lambda r: r["j_par_image"]))
        # équilibrée : distance minimale au point idéal (objectifs normalisés)
        keys = [("mask_mAP50_95_val", -1), ("p95_ms_mediane", 1)] + ([("j_par_image", 1)] if have_e else [])
        def norm(r):
            d = 0
            for k, sgn in keys:
                vals = [x[k] or 0 for x in rows]
                lo, hi = min(vals), max(vals)
                v = ((r[k] or 0) - lo) / (hi - lo) if hi > lo else 0
                d += (v if sgn > 0 else 1 - v) ** 2
            return d
        rec["equilibree"] = lab(min(front, key=norm))
        rec["note"] = ("Pareto 3 objectifs (mAP val, p95, J/image)" if have_e else
                       "Pareto PROVISOIRE 2 objectifs (énergie indisponible)")
    # Ablations embarquées (mêmes images, mêmes réglages sinon)
    def pick(**kw):
        return [r for r in rows if all(r[k] == v for k, v in kw.items())]
    abl = []
    for th in sorted({r["threads"] for r in rows}):
        a, b = pick(famille="YOLO11n-seg", moteur="onnx", precision="FP32", threads=th), pick(famille="YOLO11n-seg", moteur="ncnn", precision="FP32", threads=th)
        if a and b:
            abl.append(compare("ONNX Runtime FP32 → NCNN FP32 (%d threads)" % th, a[0], b[0]))
        a, b = pick(famille="YOLO11n-seg", moteur="ncnn", precision="FP32", threads=th), pick(famille="YOLO11n-seg", moteur="ncnn", precision="FP16", threads=th)
        if a and b:
            abl.append(compare("NCNN FP32 → FP16 (%d threads)" % th, a[0], b[0]))
        a, b = pick(famille="YOLO11n-seg", moteur="onnx", precision="FP32", threads=th), pick(famille="YOLO11n-seg", moteur="onnx", precision="INT8", threads=th)
        if a and b:
            abl.append(compare("ONNX FP32 → INT8 (%d threads)" % th, a[0], b[0]))
        a, b = pick(famille="YOLO11n-seg", moteur="ncnn", precision="FP16", threads=th), pick(famille="YOLO26n-seg", moteur="ncnn", precision="FP16", threads=th)
        if a and b:
            abl.append(compare("YOLO11n → YOLO26n, NCNN FP16 (%d threads)" % th, a[0], b[0]))
    for cid in sorted({r["config"] for r in rows}):
        a, b = pick(config=cid, threads=2), pick(config=cid, threads=4)
        if a and b:
            abl.append(compare("%s : 2 → 4 threads" % cid, a[0], b[0]))
    sci = scientific_ablation()
    analysis = {"experiment_id": exp_id, "genere": now(), "configurations": rows, "pareto": [r for r in rows if r["pareto"]],
                "recommandations": rec, "ablations_embarque": abl, "ablation_scientifique": sci}
    write_exports(exp_id, analysis)
    return analysis


def compare(label, a, b):
    def rel(x, y, lower_better):
        if x is None or y is None or x == 0:
            return None
        return round(100 * ((x - y) / x if lower_better else (y - x) / x), 1)
    return {"comparaison": label, "fps_avant": a["fps_mediane"], "fps_apres": b["fps_mediane"], "gain_fps_pct": rel(a["fps_mediane"], b["fps_mediane"], False),
            "p95_avant": a["p95_ms_mediane"], "p95_apres": b["p95_ms_mediane"], "reduction_p95_pct": rel(a["p95_ms_mediane"], b["p95_ms_mediane"], True),
            "j_avant": a["j_par_image"], "j_apres": b["j_par_image"], "gain_energie_pct": rel(a["j_par_image"], b["j_par_image"], True),
            "map_avant": a["mask_mAP50_95_val"], "map_apres": b["mask_mAP50_95_val"],
            "perte_map": round(a["mask_mAP50_95_val"] - b["mask_mAP50_95_val"], 4) if a["mask_mAP50_95_val"] is not None and b["mask_mAP50_95_val"] is not None else None}


def scientific_ablation():
    """Contribution scientifique : baseline vs variantes SAM 2 (mêmes splits, mêmes réglages, graines), depuis les record.json."""
    import glob
    groups = {"baseline": r"^baseline_s\d+$", "sam2 (IoU>=0.5)": r"^sam2_s\d+$", "sam2 strict (IoU>=0.85)": r"^sam2_strict_s\d+$",
              "sam2 copier-coller": r"^sam2cp_s\d+$", "yolo26n": r"^yolo26n_s\d+$"}
    out = []
    for g, pat in groups.items():
        v = {"val": [], "test": []}
        for f in glob.glob(os.path.join(WORK, "runs", "*", "record.json")):
            if re.match(pat, os.path.basename(os.path.dirname(f))):
                try:
                    e = json.load(open(f))["eval"]
                    for sp in v:
                        v[sp].append(e[sp]["mask_mAP50_95"])
                except Exception:
                    pass
        if v["val"]:
            out.append({"groupe": g, "graines": len(v["val"]),
                        "val_mask_mAP50_95_moyenne": round(statistics.mean(v["val"]), 4),
                        "val_ecart_type": round(statistics.stdev(v["val"]), 4) if len(v["val"]) > 1 else None,
                        "test_mask_mAP50_95_moyenne": round(statistics.mean(v["test"]), 4) if v["test"] else None})
    if out:
        b = out[0]["val_mask_mAP50_95_moyenne"]
        for o in out:
            o["delta_val_vs_baseline"] = round(o["val_mask_mAP50_95_moyenne"] - b, 4)
    return out


def write_exports(exp_id, analysis):
    import csv
    json.dump(analysis, open(os.path.join(AUTO, "experiment_results.json"), "w"), indent=2, ensure_ascii=False)
    json.dump({"pareto": analysis["pareto"], "recommandations": analysis["recommandations"]},
              open(os.path.join(AUTO, "pareto.json"), "w"), indent=2, ensure_ascii=False)
    with state_lock:
        res = [dict(r, latences_brutes_ms=None) for r in STATE["results"]]
        json.dump(STATE["logs"], open(os.path.join(AUTO, "agent_logs.json"), "w"), indent=2, ensure_ascii=False)
        json.dump(STATE["config"], open(os.path.join(AUTO, "experiment_config.json"), "w"), indent=2, ensure_ascii=False)
    if res:
        keys = ["nom", "ok", "fps", "lat_moyenne_ms", "lat_p50_ms", "lat_p95_ms", "lat_min_ms", "lat_max_ms", "lat_reseau_p50_ms",
                "puissance_nette_w", "j_par_image", "fps_par_watt", "temp_max_c", "ram_pic_mo", "taille_modele_mo", "cv_latence", "erreur"]
        with open(os.path.join(AUTO, "benchmark_results.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["experiment_id", "config", "moteur", "precision", "threads", "repetition"] + keys)
            for r in res:
                c = r.get("config") or {}
                w.writerow([exp_id, c.get("id"), c.get("moteur"), c.get("precision"), c.get("threads"), c.get("rep")] + [r.get(k) for k in keys])
    with open(os.path.join(AUTO, "ablation.csv"), "w", newline="") as f:
        w = csv.writer(f)
        rows = analysis["ablations_embarque"]
        if rows:
            w.writerow(list(rows[0].keys()))
            w.writerows([list(r.values()) for r in rows])
        w.writerow([])
        sci = analysis["ablation_scientifique"]
        if sci:
            w.writerow(list(sci[0].keys()))
            w.writerows([list(r.values()) for r in sci])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        rows = analysis["configurations"]
        fig, ax = plt.subplots(figsize=(8, 5))
        for r in rows:
            ax.scatter(r["p95_ms_mediane"], r["mask_mAP50_95_val"] or 0, s=40 + 300 * (r["j_par_image"] or 0.2),
                       c="#007c70" if r["pareto"] else "#bbbbbb", edgecolors="k", linewidths=0.5)
            ax.annotate("%s t%d" % (r["config"].replace("_", " "), r["threads"]), (r["p95_ms_mediane"], r["mask_mAP50_95_val"] or 0),
                        fontsize=7, xytext=(4, 4), textcoords="offset points")
        ax.axvline(150, ls="--", c="grey", lw=1)
        ax.set_xlabel("Latence p95 bout en bout sur Raspberry Pi 5 (ms)")
        ax.set_ylabel("mAP50-95 masques (validation, décodage Pi)")
        ax.set_title("Pareto précision – latence – énergie (taille du point = J/image ; vert = non dominé)")
        fig.tight_layout()
        fig.savefig(os.path.join(AUTO, "pareto.png"), dpi=130)
        plt.close(fig)
    except Exception as e:
        log("graphique Pareto non généré : %s" % e, "avertissement")


# ---------------------------------------------------------------------------------------------------------
def python_orchestrator(exp_id, cfg):
    """Même logique que le workflow n8n, en Python (secours si n8n n'est pas installé)."""
    try:
        deadline = time.time() + 60 * cfg["budget_minutes"]
        h = health()
        log("Santé de la Pi : %s" % h.get("raison"))
        if not h.get("connexion"):
            raise RuntimeError("Pi injoignable")
        p = plan(cfg)
        set_status("En cours", progress=[0, p["n"]])
        log("Plan : %d mesures (%s)" % (p["n"], ", ".join(sorted({c['id'] for c in p['configs']}))))
        for i, c in enumerate(p["configs"]):
            if STATE["cancel"]:
                set_status("Annulé")
                log("Campagne annulée par l'utilisateur", "avertissement")
                return
            if time.time() > deadline:
                log("Budget de temps épuisé : arrêt et rapport", "avertissement")
                break
            for _ in range(30):                                   # refroidissement / attente
                h = health()
                if h.get("ok") or not h.get("connexion"):
                    break
                set_status("Refroidissement" if h["action"] == "refroidir" else
                           ("En attente (simulation)" if h.get("simulation_en_cours") else "En cours"))
                log("Attente : %s" % h["raison"], "avertissement")
                time.sleep(20)
            set_status("En cours", current=c)
            r = run_one(c, exp_id)
            if not r.get("ok"):
                for attempt in range(1):                          # une nouvelle tentative bornée
                    log("Échec %s : %s, nouvelle tentative" % (c["id"], r.get("erreur")), "avertissement")
                    r = run_one(c, exp_id)
            r.setdefault("config", c)
            with state_lock:
                STATE["results"].append(r)
                STATE["progress"] = [i + 1, p["n"]]
            log("%s t%d r%d : %s" % (c["id"], c["threads"], c["rep"], "FPS %.2f, p95 %.0f ms, %s J" % (r["fps"], r["lat_p95_ms"], r["j_par_image"])
                                      if r.get("ok") else "ÉCHEC " + str(r.get("erreur"))))
            save_state()
        for d in sorted({c["dir"] for c in p["configs"]}):
            if STATE["cancel"]:
                break
            log("Précision (validation) : %s" % d)
            a = accuracy(d)
            with state_lock:
                STATE["accuracy"][d] = a
            log("  mAP50-95 masques val = %s" % (round(a["mask_mAP50_95_val"], 4) if a else "indisponible"))
        an = analyze(exp_id)
        with state_lock:
            STATE["analysis"] = an
        set_status("Terminé")
        log("Recommandation : %s" % an["recommandations"])
    except Exception as e:
        set_status("Échec")
        log("ÉCHEC de la campagne : %s" % e, "erreur")
    finally:
        with state_lock:
            STATE["ended"] = now()
        save_state()


def set_status(s, progress=None, current=None):
    with state_lock:
        STATE["status"] = s
        if progress is not None:
            STATE["progress"] = progress
        if current is not None:
            STATE["current"] = {k: current[k] for k in ("id", "moteur", "precision", "threads", "rep")}


def start(cfg):
    with state_lock:
        if STATE["status"] in ("En cours", "Refroidissement"):
            return {"ok": False, "erreur": "une campagne est déjà en cours", "experiment_id": STATE["experiment_id"]}
        exp_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        STATE.update(status="En cours", experiment_id=exp_id, progress=[0, 0], current=None, cancel=False, started=now(),
                     ended=None, logs=[], results=[], accuracy={}, analysis=None, config=cfg)
    # n8n d'abord ; s'il ne répond pas, orchestrateur Python
    try:
        req = urllib.request.Request(N8N_WEBHOOK, data=json.dumps({"experiment_id": exp_id, "config": cfg}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        urllib.request.urlopen(req, timeout=5).read()
        STATE["mode"] = "n8n"
        log("Campagne %s confiée à n8n (webhook)" % exp_id)
    except Exception:
        STATE["mode"] = "python"
        log("n8n indisponible : orchestrateur Python intégré (même logique)", "avertissement")
        threading.Thread(target=python_orchestrator, args=(exp_id, cfg), daemon=True).start()
    return {"ok": True, "experiment_id": exp_id, "mode": STATE["mode"]}


def validate(cfg):
    c = dict(DEFAULT_CFG)
    c.update({k: v for k, v in (cfg or {}).items() if k in DEFAULT_CFG})
    if c["image_size"] != 640 or c["batch_size"] != 1:
        raise ValueError("640x640 et batch 1 obligatoires pour les mesures officielles")
    c["threads"] = sorted({int(t) for t in c["threads"] if 1 <= int(t) <= 4})
    c["engines"] = [e for e in c["engines"] if e in ("onnx", "ncnn")]
    c["repetitions"] = max(1, min(5, int(c["repetitions"])))
    c["images_per_run"] = max(10, min(300, int(c["images_per_run"])))
    c["warmup_iterations"] = max(1, min(50, int(c["warmup_iterations"])))
    c["budget_minutes"] = max(5, min(120, float(c["budget_minutes"])))
    if not c["threads"] or not c["engines"]:
        raise ValueError("au moins un moteur et un nombre de threads")
    return c


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")      # le tableau de bord (fichier local) peut lire
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(b)

    def do_OPTIONS(self):
        self.send({})

    def body(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def do_GET(self):
        if self.path.startswith("/api/status"):
            sim = pi_simulation()
            with state_lock:
                s = {k: STATE[k] for k in ("status", "experiment_id", "mode", "progress", "current", "started", "ended", "config")}
                s["logs"] = STATE["logs"][-60:]
                s["pi_simulation"] = sim
                s["results"] = [dict(r, latences_brutes_ms=None) for r in STATE["results"]]
                s["accuracy"] = STATE["accuracy"]
                s["analysis"] = STATE["analysis"]
            return self.send(s)
        if self.path.startswith("/api/health"):
            return self.send(health())
        if self.path.startswith("/api/should_continue"):
            return self.send({"continuer": not STATE["cancel"]})
        if self.path.startswith("/api/export"):
            with state_lock:
                return self.send(dict(STATE))
        self.send({"erreur": "route inconnue"}, 404)

    def do_POST(self):
        b = self.body()
        try:
            if self.path.startswith("/api/start"):
                return self.send(start(validate(b.get("config"))))
            if self.path.startswith("/api/stop"):
                STATE["cancel"] = True
                log("Arrêt demandé : la mesure en cours se termine puis la campagne s'arrête", "avertissement")
                return self.send({"ok": True})
            if self.path.startswith("/api/plan"):
                cfg = validate(b.get("config") or STATE["config"])
                p = plan(cfg)
                set_status("En cours", progress=[0, p["n"]])
                log("Plan (n8n) : %d mesures" % p["n"])
                return self.send(p)
            if self.path.startswith("/api/run"):
                c = b["config"]
                if STATE["cancel"]:
                    return self.send({"ok": False, "annule": True})
                set_status("En cours", current=c)
                r = run_one(c, b.get("experiment_id") or STATE["experiment_id"])
                r.setdefault("config", c)
                with state_lock:
                    STATE["results"].append(r)
                    STATE["progress"][0] += 1
                log("%s t%d r%d : %s" % (c["id"], c["threads"], c["rep"], "FPS %.2f, p95 %.0f ms" % (r["fps"], r["lat_p95_ms"])
                                          if r.get("ok") else "ÉCHEC " + str(r.get("erreur"))))
                save_state()
                return self.send(dict(r, latences_brutes_ms=None))
            if self.path.startswith("/api/accuracy"):
                d = b["model_dir"]
                a = accuracy(d)
                with state_lock:
                    STATE["accuracy"][d] = a
                return self.send({"model_dir": d, "accuracy": a})
            if self.path.startswith("/api/analyze"):
                an = analyze(b.get("experiment_id") or STATE["experiment_id"])
                with state_lock:
                    STATE["analysis"] = an
                    STATE["status"] = "Annulé" if STATE["cancel"] else "Terminé"
                    STATE["ended"] = now()
                save_state()
                return self.send(an)
            if self.path.startswith("/api/log"):
                log(str(b.get("msg"))[:500], b.get("niveau", "info"))
                if b.get("status"):
                    set_status(b["status"])
                return self.send({"ok": True})
        except Exception as e:
            log("Erreur API %s : %s" % (self.path, e), "erreur")
            return self.send({"ok": False, "erreur": str(e)}, 400)
        self.send({"erreur": "route inconnue"}, 404)


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == "__main__":
    os.makedirs(os.path.join(AUTO, "experiments"), exist_ok=True)
    print("Lab API : http://127.0.0.1:%d  (n8n attendu sur %s)" % (PORT, N8N_WEBHOOK))
    Server(("127.0.0.1", PORT), H).serve_forever()
