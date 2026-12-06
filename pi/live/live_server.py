# -*- coding: utf-8 -*-
"""
live_server.py — Surveillance EN TEMPS RÉEL sur la Raspberry Pi 5 (bibliothèque standard uniquement, pas de Flask).

Le modèle tourne en boucle sur les images de test, dans l'ordre (simulation d'un vol de drone),
et un serveur web diffuse le résultat et les performances matérielles :
  http://<IP_DE_LA_PI>:8080/              tableau de bord en direct (ouvrir depuis le navigateur du PC)
  http://<IP_DE_LA_PI>:8080/metrics.json  toutes les mesures (JSON)
  http://<IP_DE_LA_PI>:8080/frame.jpg     dernière image avec masques et noms de classes
Au démarrage : 20 s de repos pour mesurer la puissance de base (soustraite ensuite).
Fichiers écrits dans resultats/ : live_<date>.csv (un échantillon toutes les 0,5 s) et
live_<date>_summary.json (même format que bench_pi.py -> importable dans tuner.html pour le Pareto).

Usage (sur la Pi) :
  ~/grn/venv/bin/python live/live_server.py --model model_ncnn --images images_test --threads 4 --port 8080
Sur un PC (test) : les capteurs de la Pi n'existent pas -> valeurs SIMULÉES, signalées partout comme « SIMULÉ ».
"""
import base64
import argparse
import collections
import datetime
import glob
import http.server
import json
import os
import re
import shutil
import socket
import socketserver
import statistics
import subprocess
import threading
import time
import urllib.parse

import cv2
import numpy as np
import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.join(KIT, "model_ncnn"), help="dossier NCNN ou fichier .onnx")
ap.add_argument("--images", default=os.path.join(KIT, "images_test"), help="dossier d'images ou fichier vidéo")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--port", type=int, default=8080)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--idle", type=float, default=20, help="secondes de repos au démarrage (puissance de base)")
ap.add_argument("--out", default=os.path.join(KIT, "resultats"))
ap.add_argument("--warmup", type=int, default=10, help="inférences de chauffe après chargement/changement de modèle (hors stats)")
ap.add_argument("--run", default="baseline_s0", help="nom du run entraîné (pour relier la précision dans tuner.html)")
ap.add_argument("--video", default=os.path.join(KIT, "videos", "plage.mp4"),
                help="vidéo de la simulation drone (Live Monitor) ; trajectoire en cache : <video>_trajectory.json (24_sim_trajectory.py)")
ap.add_argument("--config", default=os.path.join(KIT, "pi_tuner_best.yaml"),
                help="réglages d'exécution figés par 16_pi_tuner.py (ignoré si absent ; 'none' pour désactiver)")
args = ap.parse_args()
# Réglages d'exécution NCNN (défauts = référence ; remplacés par pi_tuner_best.yaml s'il existe)
TUNE = {"fp16_arith": 1, "packing": 1, "winograd": 1, "sgemm": 1, "lightmode": 1, "pool": 0, "blocktime": 20, "cv_threads": -1,
        "bf16": 0, "powersave": 0}
AFFINITY = "tous"
if args.config != "none" and os.path.exists(args.config):
    for line in open(args.config):
        line = line.split("#")[0].strip()
        if ":" not in line:
            continue
        k, v = [x.strip() for x in line.split(":", 1)]
        if k in TUNE:
            TUNE[k] = int(v)
        elif k == "threads" and "--threads" not in os.sys.argv:
            args.threads = int(v)
        elif k == "affinity" and v == "c123" and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, {1, 2, 3})               # mêmes cœurs que le tuner (1-3)
            AFFINITY = v
        elif k == "model_dir" and "--model" not in os.sys.argv:
            args.model = os.path.join(KIT, v)
    print("Réglages figés lus dans", args.config, ":", TUNE, "| threads", args.threads, "| modèle", args.model)
if TUNE["cv_threads"] >= 0:
    cv2.setNumThreads(TUNE["cv_threads"])

NC, S = 7, args.imgsz
NAMES = ["Cardboar", "Fabrics", "Glass", "Metal", "Other", "Plastic", "Wood"]
COLORS = [(52, 140, 255), (200, 0, 255), (255, 200, 0), (40, 40, 255), (0, 220, 255), (80, 255, 0), (0, 75, 150)]  # BGR
REAL_PI = shutil.which("vcgencmd") is not None
os.makedirs(args.out, exist_ok=True)
STAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


# ===================== Capteurs (vrais sur la Pi, SIMULÉS ailleurs) =====================
def vc(*a):
    try:
        return subprocess.run(["vcgencmd", *a], capture_output=True, text=True, timeout=2).stdout
    except Exception:
        return ""


def pmic_watts():
    """Somme courant x tension des rails du PMIC (même méthode que bench_pi.py)."""
    if not REAL_PI:
        load = psutil.cpu_percent(interval=None) / 100
        return 3.0 + 4.0 * load                       # SIMULÉ (PC)
    cur, volt = {}, {}
    for line in vc("pmic_read_adc").splitlines():
        m = re.match(r"\s*(\S+)_([AV]) \S+=([\d.]+)[AV]", line)
        if m:
            (cur if m.group(2) == "A" else volt)[m.group(1)] = float(m.group(3))
    return sum(cur[k] * volt[k] for k in cur if k in volt) if cur else None


def temp_c():
    if REAL_PI:
        m = re.search(r"temp=([\d.]+)", vc("measure_temp"))
        if m:
            return float(m.group(1))
    try:
        return int(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000
    except Exception:
        return None


BITS = {0: "sous-tension", 1: "fréquence plafonnée", 2: "bridage actif", 3: "limite température",
        16: "sous-tension (déjà arrivé)", 17: "plafonnement (déjà arrivé)", 18: "bridage (déjà arrivé)",
        19: "limite température (déjà arrivée)"}


def throttled():
    if not REAL_PI:
        return "SIMULÉ", []
    m = re.search(r"throttled=(0x[0-9a-fA-F]+)", vc("get_throttled"))
    if not m:
        return None, []
    v = int(m.group(1), 16)
    return m.group(1), [t for b, t in BITS.items() if v & (1 << b)]


def cpu_mhz():
    if REAL_PI:
        m = re.search(r"=(\d+)", vc("measure_clock", "arm"))
        return round(int(m.group(1)) / 1e6) if m else None
    f = psutil.cpu_freq()
    return round(f.current) if f else None


# ===================== Modèles =====================
def list_models():
    """Modèles proposés dans le sélecteur : dossiers NCNN et fichiers .onnx du kit (+ --model)."""
    found = {os.path.abspath(args.model)}
    for d in glob.glob(os.path.join(KIT, "*")):
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "model.ncnn.param")):
            found.add(os.path.abspath(d))
        if d.endswith(".onnx"):
            found.add(os.path.abspath(d))
    return sorted(found)


def model_format(path):
    n = os.path.basename(os.path.normpath(path)).lower()
    if "int8" in n:
        return "INT8"
    if path.endswith(".onnx"):
        return "FP32" if "fp32" in n else "ONNX"
    return "FP32" if "fp32" in n else "FP16"


class Model:
    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.name = os.path.basename(os.path.normpath(path))
        self.fmt = model_format(path)
        if path.endswith(".onnx"):
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = args.threads
            self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
            self.backend = "onnx"
            self.mb = os.path.getsize(path) / 1e6
        else:
            import ncnn
            self.ncnn = ncnn
            self.net = ncnn.Net()
            self.net.opt.num_threads = args.threads
            fp16 = self.fmt != "FP32"
            self.net.opt.use_fp16_storage = self.net.opt.use_fp16_packed = fp16
            self.net.opt.use_fp16_arithmetic = fp16 and bool(TUNE["fp16_arith"])
            self.net.opt.use_packing_layout = bool(TUNE["packing"])
            self.net.opt.use_winograd_convolution = bool(TUNE["winograd"])
            self.net.opt.use_sgemm_convolution = bool(TUNE["sgemm"])
            self.net.opt.lightmode = bool(TUNE["lightmode"])
            self.net.opt.openmp_blocktime = TUNE["blocktime"]
            self.net.opt.use_bf16_storage = bool(TUNE["bf16"])
            if TUNE["powersave"]:
                ncnn.set_cpu_powersave(TUNE["powersave"])
            if TUNE["pool"]:
                self.allocs = (ncnn.UnlockedPoolAllocator(), ncnn.PoolAllocator())   # gardés vivants avec le modèle
                self.net.opt.blob_allocator, self.net.opt.workspace_allocator = self.allocs
            self.net.load_param(os.path.join(path, "model.ncnn.param"))
            self.net.load_model(os.path.join(path, "model.ncnn.bin"))
            self.backend = "ncnn"
            self.mb = sum(os.path.getsize(os.path.join(path, f)) for f in ("model.ncnn.param", "model.ncnn.bin")) / 1e6

    def run_net(self, img):
        """Réseau seul (mêmes pré-traitements que bench_pi.py). -> (sortie0, prototypes, ms réseau)"""
        if self.backend == "ncnn":
            nc = self.ncnn
            mat = nc.Mat.from_pixels(img, nc.Mat.PixelType.PIXEL_BGR2RGB, S, S)
            mat.substract_mean_normalize([], [1 / 255.0] * 3)
            t = time.perf_counter()
            ex = self.net.create_extractor()
            ex.input("in0", mat)
            _, o0 = ex.extract("out0")
            _, o1 = ex.extract("out1")
            return np.array(o0), np.array(o1), (time.perf_counter() - t) * 1000
        x = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        t = time.perf_counter()
        o0, o1 = self.sess.run(None, {"images": x})
        return o0[0], o1[0], (time.perf_counter() - t) * 1000


def postprocess(o0, o1):
    """NMS + masques (même post-traitement que bench_pi.py). -> [(classe, conf, boîte xywh, masque)]"""
    pred = o0.reshape(4 + NC + 32, -1).T
    protos = o1.reshape(32, -1)
    sc = pred[:, 4:4 + NC]
    cls = sc.argmax(1)
    conf = sc[np.arange(len(cls)), cls]
    k = conf >= args.conf
    pred, cls, conf = pred[k], cls[k], conf[k]
    if not len(pred):
        return []
    xywh = pred[:, :4]
    boxes = np.stack([xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 1] - xywh[:, 3] / 2, xywh[:, 2], xywh[:, 3]], 1)
    idx = np.array(cv2.dnn.NMSBoxesBatched(boxes.tolist(), conf.tolist(), cls.tolist(), args.conf, 0.7)).reshape(-1)[:100]
    side = int(round(protos.shape[1] ** 0.5))
    P = protos.reshape(32, side, side)
    sc_ = S // side                                   # 640 / 160 = 4
    out = []
    for i in idx:
        x0, y0, w, h = boxes[i]
        xa, ya, xb, yb = max(0, int(x0)), max(0, int(y0)), min(S, int(x0 + w)), min(S, int(y0 + h))
        mk = np.zeros((S, S), bool)
        if xb > xa and yb > ya:
            # Masque calculé seulement dans la boîte (résultat identique pixel pour pixel au calcul sur
            # l'image entière, vérifié sur les 587 images du test) : beaucoup plus rapide.
            px0, py0 = max(0, xa // sc_ - 1), max(0, ya // sc_ - 1)
            px1, py1 = min(side, -(-xb // sc_) + 1), min(side, -(-yb // sc_) + 1)
            sub = pred[i, 4 + NC:] @ P[:, py0:py1, px0:px1].reshape(32, -1)
            sub = (1 / (1 + np.exp(-sub))).reshape(py1 - py0, px1 - px0).astype(np.float32)
            big = cv2.resize(sub, ((px1 - px0) * sc_, (py1 - py0) * sc_), interpolation=cv2.INTER_LINEAR) > 0.5
            mk[ya:yb, xa:xb] = big[ya - py0 * sc_:yb - py0 * sc_, xa - px0 * sc_:xb - px0 * sc_]
        out.append((int(cls[i]), float(conf[i]), boxes[i], mk))
    return out


def draw_q(img, dets):
    return draw(img, dets, 70)


def draw(img, dets, q=75):
    o = img.copy()
    for c, cf, b, mk in dets:
        o[mk] = (0.45 * o[mk] + 0.55 * np.array(COLORS[c])).astype(np.uint8)
        x, y = int(b[0]), int(b[1])
        cv2.rectangle(o, (x, y), (int(b[0] + b[2]), int(b[1] + b[3])), COLORS[c], 2)
        cv2.putText(o, "%s %.2f" % (NAMES[c], cf), (x, max(14, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(o, "%s %.2f" % (NAMES[c], cf), (x, max(14, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[c], 1)
    return cv2.imencode(".jpg", o, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


# ===================== Source d'images : dossier (dans l'ordre) ou vidéo =====================
class Source:
    def __init__(self, p):
        self.video = os.path.isfile(p)
        if self.video:
            self.cap = cv2.VideoCapture(p)
            self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        else:
            self.files = sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith((".jpg", ".jpeg", ".png")))
            self.n = len(self.files)
        self.i = 0

    def next(self):
        if self.video:
            ok, img = self.cap.read()
            if not ok:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, img = self.cap.read()
            name = "frame %d" % self.i
        else:
            f = self.files[self.i % self.n]
            img, name = cv2.imread(f), os.path.basename(f)
        self.i += 1
        if img.shape[:2] != (S, S):
            img = cv2.resize(img, (S, S))
        return img, name


# ===================== État partagé =====================
lock = threading.Lock()
model = Model(args.model)
src = Source(args.images)
ROLL = 100                                      # fenêtre glissante (images)
st = {"mode": "direct", "phase": "repos", "running": True, "frames": 0, "jpg": b"", "last": {}, "idle_w": None,
      "t0": time.time(), "lat_e2e": collections.deque(maxlen=ROLL), "lat_net": collections.deque(maxlen=ROLL),
      "all_e2e": [], "all_net": [], "frame_times": collections.deque(maxlen=3000),
      "dets": collections.deque(maxlen=ROLL), "bench_w": [], "bench_t0": None, "bench_frames": 0}
history = collections.deque(maxlen=360)        # 3 min à 0,5 s
proc = psutil.Process()
csv_path = os.path.join(args.out, "live_%s.csv" % STAMP)
sum_path = os.path.join(args.out, "live_%s_summary.json" % STAMP)
csv_f = open(csv_path, "w")
csv_f.write("t_s,phase,modele,format,fps,p50_ms,p95_ms,p50_cumul_ms,p95_cumul_ms,reseau_p50_ms,watts,watts_net,"
            "j_par_image,temp_c,throttled,cpu_mhz,cpu_pct,rss_mo,detections_moy,capteurs\n")


def pct(v, q):
    v = sorted(v)
    return round(v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))], 1) if v else None


def score_fps(f):
    return 6 if f >= 10 else 4 if f >= 5 else 2 if f >= 2 else 0


def score_p95(p):
    return None if p is None else 4 if p < 150 else 2 if p <= 500 else 1


def snapshot():
    """Mesures instantanées (appelé sous verrou)."""
    now = time.time()
    run = st["phase"] == "inférence"
    fps = sum(1 for x in st["frame_times"] if now - x <= 5) / 5 if run else 0.0
    e, n = list(st["lat_e2e"]), list(st["lat_net"])
    return {"t": round(now - st["t0"], 1), "phase": st["phase"], "fps": round(fps, 2),
            "p50": pct(e, .5), "p95": pct(e, .95), "p50_cumul": pct(st["all_e2e"], .5),
            "p95_cumul": pct(st["all_e2e"], .95), "net_p50": pct(n, .5), "net_p95": pct(n, .95),
            "dets": round(statistics.mean(st["dets"]), 2) if st["dets"] else 0}


def summary():
    """Résumé au format bench_pi.py (importable dans tuner.html)."""
    with lock:
        e, n = st["all_e2e"], st["all_net"]
        dur = (time.time() - st["bench_t0"]) if st["bench_t0"] else 0
        bw = st["bench_w"]
        idle = st["idle_w"]
        frames = st["bench_frames"]
    fps = frames / dur if dur else 0
    pb = statistics.mean(bw) if bw else None
    pn = (pb - idle) if (pb is not None and idle is not None) else None
    return {"nom": "live_%s" % STAMP, "run": args.run, "source": "live_server.py", "capteurs": "réels (Pi 5)" if REAL_PI else "SIMULÉS (PC)",
            "backend": model.backend, "modele": model.name, "format": "ncnn_fp16" if model.backend == "ncnn" else
            ("onnx_int8" if model.fmt == "INT8" else "onnx"), "precision_format": model.fmt, "imgsz": S,
            "threads": args.threads, "inferences": len(e), "duree_s": round(dur, 1),
            "chauffe": {"inferences": args.warmup, "duree_ms": st.get("warmup_ms")}, "taille_modele_Mo": round(model.mb, 2),
            "ram_rss_Mo": round(proc.memory_info().rss / 1e6, 1),
            "latence_reseau_ms": {"moyenne": round(statistics.mean(n), 1) if n else None, "p50": pct(n, .5), "p95": pct(n, .95)},
            "latence_bout_en_bout_ms": {"moyenne": round(statistics.mean(e), 1) if e else None, "p50": pct(e, .5), "p95": pct(e, .95)},
            "fps_bout_en_bout": round(fps, 2),
            "puissance_W": {"repos": idle, "bench": round(pb, 3) if pb is not None else None,
                            "nette": round(pn, 3) if pn is not None else None, "source": "PMIC Pi 5" if REAL_PI else "SIMULÉ"},
            "energie_J_par_image_nette": round(pn / fps, 3) if (pn is not None and fps) else None,
            "fps_par_watt_net": round(fps / pn, 2) if (pn and pn > 0) else None,
            "temperature_max_c": max((h["temp"] for h in history if h.get("temp") is not None), default=None),
            "throttled_vus": sorted({h["throttled"] for h in history if h.get("throttled")}),
            "score_fps": score_fps(fps), "score_p95": score_p95(pct(e, .95))}


def sensors():
    idle = []
    psutil.cpu_percent()
    while True:
        w, tc, (th, th_txt), mhz = pmic_watts(), temp_c(), throttled(), cpu_mhz()
        cpu = psutil.cpu_percent()
        with lock:
            s = snapshot()
            if st["phase"] == "repos" and w is not None:
                idle.append(w)
            elif st["idle_w"] is None and idle:
                st["idle_w"] = round(statistics.mean(idle), 3)
            if st["phase"] == "inférence" and st["running"] and w is not None:
                st["bench_w"].append(w)
            wn = (w - st["idle_w"]) if (w is not None and st["idle_w"] is not None) else None
            s.update({"w": round(w, 3) if w is not None else None, "w_net": round(wn, 3) if wn is not None else None,
                      "j_img": round(wn / s["fps"], 3) if (wn is not None and s["fps"] > 0) else None,
                      "temp": tc, "throttled": th, "throttled_txt": th_txt, "mhz": mhz, "cpu": cpu,
                      "rss": round(proc.memory_info().rss / 1e6, 1), "model": model.name, "fmt": model.fmt})
            history.append(s)
        csv_f.write(",".join(str(x) for x in (s["t"], s["phase"], s["model"], s["fmt"], s["fps"], s["p50"], s["p95"],
                    s["p50_cumul"], s["p95_cumul"], s["net_p50"], s["w"], s["w_net"], s["j_img"], s["temp"], s["throttled"],
                    s["mhz"], s["cpu"], s["rss"], s["dets"], "pi" if REAL_PI else "SIMULE")) + "\n")
        csv_f.flush()
        if int(s["t"] * 2) % 20 == 0 and st["bench_t0"]:      # résumé toutes les 10 s
            json.dump(summary(), open(sum_path, "w"), indent=2, ensure_ascii=False)
        time.sleep(0.5)


def warm_up(m):
    """Chauffe : quelques inférences complètes, exclues de toutes les statistiques (temps rapporté à part)."""
    t = time.perf_counter()
    for _ in range(args.warmup):
        img, _ = src.next()
        postprocess(*m.run_net(img)[:2])
    return round((time.perf_counter() - t) * 1000, 1)


# ===================== Simulation drone (Live Monitor) =====================
# Exclusion mutuelle : UNE seule inférence sur la Pi. Quand la page Live Monitor interroge /simulation.json,
# le même fil d'inférence passe sur la vidéo de la plage ; la « segmentation des déchets en direct » (page /) est
# alors COUPÉE (plus d'image ni de mesures pour elle) et reprend 4 s après la fermeture du Live Monitor.
# Un verrou de l'appareil (/tmp/grn_simulation.lock) signale le mode aux autres outils (Lab API / n8n, jury.sh).
simulation_until = 0.0
sim_block_until = 0.0
simulation_frame = None
SIM_LOCK = "/tmp/grn_simulation.lock"
VIDEO_OK = os.path.isfile(args.video)
sim_src = Source(args.video) if VIDEO_OK else None
# Toutes les images de la vidéo sont décodées UNE fois en mémoire (162 x 640x640 ≈ 200 Mo) : se repositionner dans un
# MP4 (cap.set) coûte ~30 ms sur PC et bien plus sur la Pi à chaque image ; lire en mémoire ne coûte presque rien.
SIM_FRAMES = []
if VIDEO_OK:
    while True:
        _ok, _f = sim_src.cap.read()
        if not _ok:
            break
        SIM_FRAMES.append(_f if _f.shape[:2] == (S, S) else cv2.resize(_f, (S, S)))
# images originales déjà encodées (JPEG base64) une fois pour toutes : la vidéo est statique
SIM_RAW = [base64.b64encode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 70])[1]).decode("ascii") for f in SIM_FRAMES]
TRAJ = None
_tj = os.path.splitext(args.video)[0] + "_trajectory.json"
if VIDEO_OK and os.path.exists(_tj):
    TRAJ = json.load(open(_tj))                      # trajectoire x/y calculée une fois (corrélation de phase), en cache
elif VIDEO_OK:                                       # pas de cache : calcul rapide au démarrage (même méthode)
    _cap, _g, _x, _y, _t = cv2.VideoCapture(args.video), None, 0.0, 0.0, []
    _w = cv2.createHanningWindow((320, 320), cv2.CV_32F)
    _fps = _cap.get(cv2.CAP_PROP_FPS) or 9.0
    while True:
        _ok, _f = _cap.read()
        if not _ok:
            break
        _gr = cv2.resize(cv2.cvtColor(_f, cv2.COLOR_BGR2GRAY), (320, 320)).astype(np.float32)
        _dx = _dy = 0.0
        if _g is not None:
            (_dx, _dy), _r = cv2.phaseCorrelate(_g, _gr, _w)
            _dx, _dy = -_dx * 2, -_dy * 2
        _x += _dx; _y += _dy; _g = _gr
        _t.append({"i": len(_t), "t": len(_t) / _fps, "x": _x, "y": _y, "vitesse_m_s": round(np.hypot(_dx, _dy) * _fps * 0.02, 3),
                   "suivi": "suivi"})
    TRAJ = {"fps": _fps, "images": len(_t), "trajectoire": _t, "panorama": None}


import atexit
import signal
atexit.register(lambda: set_sim_lock(False))
signal.signal(signal.SIGTERM, lambda *a: (set_sim_lock(False), os._exit(0)))   # le verrou disparaît quand le serveur s'arrête


sim_job, sim_evt = {"pair": None}, threading.Event()


def sim_encoder():
    """Dessine les masques et encode le JPEG hors du fil d'inférence (qualité 70). Une seule image en attente : la plus récente."""
    global simulation_frame
    if hasattr(os, "nice"):
        os.nice(5)  # Lower encoder priority on Linux.
    while True:
        sim_evt.wait(); sim_evt.clear()
        with lock:
            pair, sim_job["pair"] = sim_job["pair"], None
        if not pair:
            continue
        img, dets = pair.pop("_img"), pair.pop("_dets")
        o = draw_q(img, dets)
        pair["mask"] = base64.b64encode(o).decode("ascii")
        with lock:
            simulation_frame = pair


def sim_active():
    return time.monotonic() < simulation_until


def set_sim_lock(on):
    try:
        if on:
            with open(SIM_LOCK, "w") as f:
                json.dump({"mode": "simulation", "pid": os.getpid(), "depuis": time.time()}, f)
        elif os.path.exists(SIM_LOCK):
            os.remove(SIM_LOCK)
    except OSError:
        pass


def worker():
    global simulation_frame
    time.sleep(args.idle)
    w = warm_up(model)
    with lock:
        st["warmup_ms"] = w
        st["phase"] = "inférence"
        reset_stats()
    next_preview = 0.0
    sim_was, sim_t0 = False, 0.0
    while True:
        with lock:
            running = st["running"]
            m = model
        sim = VIDEO_OK and sim_active()
        if sim != sim_was:                                   # changement de mode : statistiques remises à zéro
            set_sim_lock(sim)
            with lock:
                st["mode"] = "simulation" if sim else "direct"
                reset_stats()
            sim_was, sim_t0 = sim, time.monotonic()
        if not running:
            time.sleep(0.2)
            continue
        t0 = time.perf_counter()
        if sim:
            # vidéo synchronisée sur le temps réel : l'image affichée est celle de l'instant vidéo courant
            # (même vitesse que la vraie vidéo, quelle que soit la vitesse d'inférence)
            fps_v = TRAJ["fps"]
            position = int((time.monotonic() - sim_t0) * fps_v) % TRAJ["images"]
            position = position % len(SIM_FRAMES)
            img = SIM_FRAMES[position]
            name = "plage %d" % position
        else:
            img, name = src.next()
        o0, o1, t_net = m.run_net(img)
        dets = postprocess(o0, o1)
        t_e2e = (time.perf_counter() - t0) * 1000           # bout en bout : lecture + réseau + NMS + masques
        jpg = draw(img, dets) if (not sim and st["frames"] % 5 == 0) else None
        pair = None
        now = time.monotonic()
        if sim and now >= next_preview:
            next_preview = now + 0.25  # At most four synchronized previews per second.
            # dessin des masques + JPEG faits dans un AUTRE thread (sim_encoder) : l'inférence n'attend pas
            p = TRAJ["trajectoire"][position]
            pair = {"raw": SIM_RAW[position], "_img": img, "_dets": dets, "position": position,
                    "total": TRAJ["images"], "x": p["x"], "y": p["y"], "t_video": round(position / fps_v, 2),
                    "vitesse_m_s": p.get("vitesse_m_s"), "cap_deg": p.get("cap_deg"),
                    "tracking": "trajectoire vidéo (corrélation de phase, %s)" % p.get("suivi", "suivi"),
                    "model": m.name, "n": len(dets),
                    "classes": dict(collections.Counter(NAMES[c] for c, *_ in dets))}
        with lock:
            if m is not model:                               # modèle changé pendant l'image : on l'ignore
                continue
            st["lat_e2e"].append(t_e2e); st["all_e2e"].append(t_e2e)
            st["lat_net"].append(t_net); st["all_net"].append(t_net)
            st["frame_times"].append(time.time())
            st["dets"].append(len(dets))
            st["frames"] += 1; st["bench_frames"] += 1
            if pair:
                pair.update(id=st["frames"], metrics=dict(history[-1]) if history else {},
                            sensors_real=REAL_PI)
                sim_job["pair"] = pair                       # le thread d'encodage prend toujours la plus récente
                sim_evt.set()
            if jpg and not sim:                              # la page « en direct » est coupée pendant la simulation
                st["jpg"] = jpg
                st["last"] = {"image": name, "n": len(dets), "position_vol": "%d / %d" % ((src.i - 1) % max(1, src.n) + 1, src.n),
                              "classes": dict(collections.Counter(NAMES[c] for c, *_ in dets))}


def reset_stats():
    for k in ("lat_e2e", "lat_net", "frame_times", "dets"):
        st[k].clear()
    st["all_e2e"], st["all_net"], st["bench_w"] = [], [], []
    st["bench_t0"], st["bench_frames"] = time.time(), 0


PAGE = os.path.join(HERE, "index.html")


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, body, ctype, code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):                                       # sendBeacon (fermeture de l'onglet Live Monitor)
        n = int(self.headers.get("Content-Length", 0) or 0)
        if n:
            self.rfile.read(n)
        if self.path.startswith("/api/sim_release"):
            return self.do_GET()
        self.send(b'{"ok":false}', "application/json", 404)

    def do_GET(self):
        global model, simulation_until, sim_block_until
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        assets = {"/simulation": ("simulation.html", "text/html; charset=utf-8"),
                  "/simulation.js": ("simulation.js", "application/javascript"),
                  "/scene.js": ("scene.js", "application/javascript"),
                  "/vendor/three-r160.min.js": ("vendor/three-r160.min.js", "application/javascript")}
        if u.path in assets:
            filename, content_type = assets[u.path]
            with open(os.path.join(HERE, filename), "rb") as f:
                return self.send(f.read(), content_type)
        if u.path == "/api/sim_release":                     # l'onglet Live Monitor est caché/fermé, ou « Reprendre ici »
            with lock:
                simulation_until = 0.0
                if q.get("claim"):
                    sim_block_until = time.monotonic() + 15
            return self.send(b'{"ok":true}', "application/json")
        if u.path == "/api/jury":                            # bouton « Mesure officielle (jury) »
            import subprocess
            subprocess.Popen(["bash", os.path.join(KIT, "jury_bouton.sh")], start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
            return self.send(b'{"ok":true}', "application/json")
        if u.path == "/jury_result.json":
            pj = os.path.join(KIT, "resultats", "jury_bouton.json")
            body = open(pj, "rb").read() if os.path.exists(pj) else b'{"etat":"aucune"}'
            return self.send(body, "application/json")
        if u.path == "/trajectory.json":                     # trajectoire complète + infos du panorama (fond de la vue 3D)
            meta = {k: v for k, v in (TRAJ or {}).items()}
            meta["video"] = os.path.basename(args.video) if VIDEO_OK else None
            return self.send(json.dumps(meta).encode(), "application/json")
        if u.path == "/panorama.jpg":
            pj = os.path.splitext(args.video)[0] + "_panorama.jpg"
            if os.path.exists(pj):
                with open(pj, "rb") as f:
                    return self.send(f.read(), "image/jpeg")
            return self.send(b"", "image/jpeg", 404)
        if u.path == "/simulation.json":
            if not VIDEO_OK:
                return self.send(json.dumps({"frame": None, "running": False, "phase": "vidéo absente : " + args.video,
                                             "sensors_real": REAL_PI, "metrics": {}}).encode(), "application/json")
            with lock:
                # seuls les onglets Live Monitor à jour et VISIBLES (paramètre v=2) prennent la Pi ; les anciens onglets restés
                # ouverts en arrière-plan ne coupent plus la démo
                if q.get("v") and time.monotonic() > sim_block_until:
                    simulation_until = time.monotonic() + 4
                frame = simulation_frame
                if frame and str(frame["id"]) == q.get("after", [""])[0]:
                    frame = None
                data = {"frame": frame, "running": st["running"], "phase": st["phase"],
                        "sensors_real": REAL_PI, "metrics": dict(history[-1]) if history else {}}
            return self.send(json.dumps(data).encode(), "application/json")
        if u.path == "/metrics.json":
            with lock:
                s = history[-1] if history else {}
                d = {"capteurs_reels": REAL_PI, "running": st["running"], "phase": st["phase"],
                     "mode": st.get("mode", "direct"),
                     "modele": model.name, "format": model.fmt, "backend": model.backend, "imgsz": S,
                     "threads": args.threads, "reglages": dict(TUNE, affinity=AFFINITY), "taille_modele_Mo": round(model.mb, 2), "inferences": st["bench_frames"],
                     "idle_w": st["idle_w"], "idle_s": args.idle,
                     "warmup": {"inferences": args.warmup, "duree_ms": st.get("warmup_ms")}, "last": st["last"], "now": s,
                     "score_fps": score_fps(s.get("fps", 0)), "score_p95": score_p95(s.get("p95")),
                     "history": list(history)[-int(q.get("n", ["240"])[0]):],
                     "models": list_models(), "model_path": model.path,
                     "carte": open("/proc/device-tree/model").read().strip("\x00") if os.path.exists("/proc/device-tree/model")
                     else socket.gethostname() + " (PC de test)",
                     "ram_totale_Mo": round(psutil.virtual_memory().total / 1e6)}
            self.send(json.dumps(d).encode(), "application/json")
        elif u.path == "/frame.jpg":
            with lock:
                b = st["jpg"]
            self.send(b, "image/jpeg")
        elif u.path == "/summary.json":
            self.send(json.dumps(summary(), ensure_ascii=False, indent=2).encode(), "application/json")
        elif u.path in ("/api/start", "/api/stop"):
            with lock:
                go = u.path.endswith("start")
                if go and not st["running"] and st.get("pause_t") and st["bench_t0"]:
                    st["bench_t0"] += time.time() - st["pause_t"]      # le temps de pause ne compte pas
                if not go and st["running"]:
                    st["pause_t"] = time.time()
                st["running"] = go
            self.send(b'{"ok":true}', "application/json")
        elif u.path == "/api/model":
            p = q.get("path", [""])[0]
            if p not in list_models():
                return self.send(b'{"ok":false,"erreur":"modele inconnu"}', "application/json", 400)
            json.dump(summary(), open(sum_path, "w"), indent=2, ensure_ascii=False)   # on garde le résumé de l'ancien
            new = Model(p)
            w = warm_up(new)                             # chauffe du nouveau modèle, hors statistiques
            with lock:
                model = new
                st["warmup_ms"] = w
                reset_stats()
            self.send(b'{"ok":true}', "application/json")
        else:
            self.send(open(PAGE, "rb").read(), "text/html; charset=utf-8")


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


threading.Thread(target=sensors, daemon=True).start()
threading.Thread(target=worker, daemon=True).start()
threading.Thread(target=sim_encoder, daemon=True).start()
ips = subprocess.run(["hostname", "-I"], capture_output=True, text=True).stdout.split() or ["localhost"]
print("Capteurs : %s" % ("réels (vcgencmd, Pi 5)" if REAL_PI else "SIMULÉS (pas de vcgencmd : PC de test)"))
print("Tableau de bord en direct : http://%s:%d/" % (ips[0], args.port))
print("Repos %.0f s (puissance de base), puis inférence en continu. Ctrl+C pour arrêter." % args.idle)
print("Journal : %s\nRésumé : %s" % (csv_path, sum_path))
try:
    Server(("0.0.0.0", args.port), Handler).serve_forever()
except KeyboardInterrupt:
    json.dump(summary(), open(sum_path, "w"), indent=2, ensure_ascii=False)
    print("\nArrêt. Résumé écrit :", sum_path)
