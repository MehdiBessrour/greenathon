# -*- coding: utf-8 -*-
"""
bench_pi.py — Benchmark du modèle NCNN (yolo11n-seg 640x640) SUR la Raspberry Pi 5.

Autonome : n'a besoin que de  ncnn, numpy, opencv-python-headless, psutil  (pas de PyTorch).
Pour chaque image (vraies images de test, 640x640) on mesure :
  - le temps "réseau seul" (inférence NCNN) ;
  - le temps "bout en bout" (lecture image -> prétraitement -> réseau -> NMS -> masques à 640x640),
    c'est ce que le jury verra en démo.
En parallèle, toutes les 0,5 s : puissance (PMIC de la Pi 5 : somme courant x tension des rails),
température, drapeaux de bridage (throttling).

Usage (sur la Pi) :
  python3 bench_pi.py --model model_ncnn --images images_test --threads 4 --n 300
  python3 bench_pi.py --model model_ncnn --images images_test --threads 4 --duration 300   # 5 min soutenu
Sorties dans --out (défaut : resultats/<nom>) : latences.csv, capteurs.csv, summary.json
"""
import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import threading
import time

import cv2
import numpy as np
import psutil

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True,
                help="dossier NCNN (model.ncnn.param + model.ncnn.bin) OU fichier .onnx (ONNX Runtime, ex. INT8)")
ap.add_argument("--images", required=True, help="dossier d'images de test")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--n", type=int, default=300, help="nombre d'inférences mesurées")
ap.add_argument("--duration", type=float, default=0, help="si > 0 : tourne pendant ce nombre de secondes")
ap.add_argument("--warmup", type=int, default=20)
ap.add_argument("--idle", type=float, default=30, help="secondes de repos mesurées avant le benchmark")
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--fp16", type=int, default=1, help="1 = calcul FP16 si le CPU le permet (ARMv8.2, Pi 5 oui)")
ap.add_argument("--pipeline", type=int, default=0,
                help="1 = lecture/prétraitement et post-traitement en parallèle de l'inférence (files de profondeur --qdepth)")
ap.add_argument("--qdepth", type=int, default=1, help="profondeur des files du pipeline (1 = latence minimale)")
ap.add_argument("--fastmask", type=int, default=0,
                help="1 = masques calculés seulement dans la boîte de chaque objet (au lieu de l'image entière)")
# Options du moteur NCNN (n'influencent que la VITESSE ; les prédictions sont vérifiées par 16_pi_tuner.py)
ap.add_argument("--winograd", type=int, default=1, help="convolutions Winograd (NCNN)")
ap.add_argument("--sgemm", type=int, default=1, help="convolutions SGEMM (NCNN)")
ap.add_argument("--packing", type=int, default=1, help="disposition mémoire « packing » (NCNN)")
ap.add_argument("--powersave", type=int, default=0, help="cœurs utilisés : 0 = tous, 1 = petits, 2 = gros (NCNN)")
ap.add_argument("--blocktime", type=int, default=20, help="attente active OpenMP en ms (NCNN)")
ap.add_argument("--cv_threads", type=int, default=-1, help="threads OpenCV pour le post-traitement (-1 = défaut)")
ap.add_argument("--fp16_arith", type=int, default=-1, help="calcul FP16 (-1 = comme --fp16)")
ap.add_argument("--vulkan", type=int, default=0, help="1 = calcul sur le GPU de la Pi (Vulkan, VideoCore VII)")
ap.add_argument("--local_pool", type=int, default=1, help="allocateur local en pool (NCNN, défaut 1)")
ap.add_argument("--bf16", type=int, default=0, help="1 = stockage bf16 (NCNN)")
ap.add_argument("--lightmode", type=int, default=1, help="libère la mémoire intermédiaire (NCNN)")
ap.add_argument("--pool", type=int, default=0, help="1 = allocateurs « pool » pour blobs et espace de travail (NCNN)")
# Post-traitement (peut changer la précision : mesurée sur la VAL par 16_pi_tuner.py)
ap.add_argument("--nms_iou", type=float, default=0.7)
ap.add_argument("--max_det", type=int, default=100)
ap.add_argument("--mask_thr", type=float, default=0.5)
ap.add_argument("--interp", default="linear", choices=["linear", "nearest", "cubic"])
ap.add_argument("--config", default=None, help="fichier pi_tuner_best.yaml (réglages figés, appliqués avant le reste)")
ap.add_argument("--offset", type=int, default=0, help="commencer à la i-ème image (instances différentes pour le tuner tour 3)")
ap.add_argument("--save_preds", default=None, help="fichier JSON des prédictions (contrôle de précision)")
ap.add_argument("--name", default=None)
ap.add_argument("--out", default=None)
args = ap.parse_args()
if args.config and os.path.exists(args.config):
    # format simple « clé: valeur » (pas besoin de PyYAML sur la Pi)
    for line in open(args.config):
        line = line.split("#")[0].strip()
        if ":" in line:
            k, v = [x.strip() for x in line.split(":", 1)]
            if hasattr(args, k) and k not in ("images", "n", "name", "out", "idle", "warmup", "save_preds", "config", "duration"):
                cur = getattr(args, k)
                setattr(args, k, type(cur)(v) if cur is not None and not isinstance(cur, bool) else v)
INTERP = {"linear": cv2.INTER_LINEAR, "nearest": cv2.INTER_NEAREST, "cubic": cv2.INTER_CUBIC}[args.interp]

name = args.name or ("t%d_%s" % (args.threads, "soutenu%ds" % args.duration if args.duration else "n%d" % args.n))
out = args.out or os.path.join("resultats", name)
os.makedirs(out, exist_ok=True)
NC = 7
NAMES = ["Cardboar", "Fabrics", "Glass", "Metal", "Other", "Plastic", "Wood"]
HAS_VC = shutil.which("vcgencmd") is not None


# --- Capteurs de la Pi 5 -------------------------------------------------------------------------
def vc(*a):
    try:
        return subprocess.run(["vcgencmd", *a], capture_output=True, text=True, timeout=2).stdout
    except Exception:
        return ""


def pmic_watts():
    """Somme courant x tension de tous les rails du PMIC (vcgencmd pmic_read_adc)."""
    cur, volt = {}, {}
    for line in vc("pmic_read_adc").splitlines():
        m = re.match(r"\s*(\S+)_([AV]) \S+=([\d.]+)[AV]", line)
        if m:
            (cur if m.group(2) == "A" else volt)[m.group(1)] = float(m.group(3))
    return sum(cur[k] * volt[k] for k in cur if k in volt) if cur else float("nan")


def temp_c():
    if HAS_VC:
        m = re.search(r"temp=([\d.]+)", vc("measure_temp"))
        if m:
            return float(m.group(1))
    try:
        return int(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000
    except Exception:
        return float("nan")


def throttled():
    m = re.search(r"throttled=(0x[0-9a-fA-F]+)", vc("get_throttled")) if HAS_VC else None
    return m.group(1) if m else ""


samples = []          # (t, watts, temp, throttled, phase)
phase = ["repos"]
stop = threading.Event()


def sampler():
    while not stop.is_set():
        samples.append((time.time(), pmic_watts() if HAS_VC else float("nan"), temp_c(), throttled(), phase[0]))
        stop.wait(0.5)


# --- Modèle : NCNN (dossier) ou ONNX Runtime (fichier .onnx) -------------------------------------
BACKEND = "onnx" if args.model.endswith(".onnx") else "ncnn"
if BACKEND == "ncnn":
    import ncnn
    net = ncnn.Net()
    net.opt.num_threads = args.threads
    net.opt.use_fp16_storage = net.opt.use_fp16_packed = bool(args.fp16)
    net.opt.use_fp16_arithmetic = bool(args.fp16) if args.fp16_arith < 0 else bool(args.fp16_arith)
    net.opt.lightmode = bool(args.lightmode)
    if args.pool:
        # les allocateurs doivent rester vivants tant que le réseau existe (références globales)
        BLOB_ALLOC, WORK_ALLOC = ncnn.UnlockedPoolAllocator(), ncnn.PoolAllocator()
        net.opt.blob_allocator = BLOB_ALLOC
        net.opt.workspace_allocator = WORK_ALLOC
    net.opt.use_vulkan_compute = bool(args.vulkan) and ncnn.get_gpu_count() > 0
    if args.vulkan and not net.opt.use_vulkan_compute:
        print("ATTENTION : pas de GPU Vulkan détecté, calcul sur CPU")
    net.opt.use_bf16_storage = bool(args.bf16)
    if hasattr(net.opt, "use_local_pool_allocator"):    # absent de certaines versions Python de NCNN
        net.opt.use_local_pool_allocator = bool(args.local_pool)
    net.opt.use_winograd_convolution = bool(args.winograd)
    net.opt.use_sgemm_convolution = bool(args.sgemm)
    net.opt.use_packing_layout = bool(args.packing)
    net.opt.openmp_blocktime = args.blocktime
    if args.powersave:
        ncnn.set_cpu_powersave(args.powersave)
    net.load_param(os.path.join(args.model, "model.ncnn.param"))
    net.load_model(os.path.join(args.model, "model.ncnn.bin"))
    model_mb = sum(os.path.getsize(os.path.join(args.model, f)) for f in ("model.ncnn.param", "model.ncnn.bin")) / 1e6
else:
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.model, so, providers=["CPUExecutionProvider"])
    model_mb = os.path.getsize(args.model) / 1e6
if args.cv_threads >= 0:
    cv2.setNumThreads(args.cv_threads)
files = sorted(os.path.join(args.images, f) for f in os.listdir(args.images)
               if f.lower().endswith((".jpg", ".jpeg", ".png")))
files = files[args.offset % len(files):] + files[:args.offset % len(files)] if files else files
assert files, "aucune image dans " + args.images


def pre(path):
    """Étape 1 : lecture + prétraitement (thread séparé en mode --pipeline)."""
    img = cv2.imread(path)
    if img.shape[:2] != (640, 640):              # les images de test font déjà 640x640
        img = cv2.resize(img, (640, 640))
    if BACKEND == "ncnn":
        mat = ncnn.Mat.from_pixels(img, ncnn.Mat.PixelType.PIXEL_BGR2RGB, 640, 640)
        mat.substract_mean_normalize([], [1 / 255.0] * 3)
        return mat
    return np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def net_run(x):
    """Étape 2 : réseau seul. -> (sortie0 (43 x 8400), prototypes (32 x 160 x 160), ms)"""
    t = time.perf_counter()
    if BACKEND == "ncnn":
        ex = net.create_extractor()
        ex.input("in0", x)
        _, o0 = ex.extract("out0")                   # (4 + 7 classes + 32 coefs) x 8400
        _, o1 = ex.extract("out1")                   # 32 x 160 x 160 prototypes
        o0, o1 = np.array(o0), np.array(o1)
    else:
        o0, o1 = sess.run(None, {"images": x})
        o0, o1 = o0[0], o1[0]
    return o0, o1, (time.perf_counter() - t) * 1000


def post(o0, o1):
    """Étape 3 : filtre de confiance + NMS + masques 640x640 coupés à la boîte.
    -> (classes, confiances, boîtes xywh, masques booléens N x 640 x 640)"""
    pred = o0.reshape(4 + NC + 32, -1).T
    protos = o1.reshape(32, 160, 160)
    scores = pred[:, 4:4 + NC]
    cls = scores.argmax(1)
    conf = scores[np.arange(len(cls)), cls]
    keep = conf >= args.conf
    pred, cls, conf = pred[keep], cls[keep], conf[keep]
    if len(pred) == 0:
        return cls, conf, np.zeros((0, 4)), np.zeros((0, 640, 640), bool)
    xywh = pred[:, :4]
    boxes = np.stack([xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 1] - xywh[:, 3] / 2, xywh[:, 2], xywh[:, 3]], 1)
    idx = cv2.dnn.NMSBoxesBatched(boxes.tolist(), conf.tolist(), cls.tolist(), args.conf, args.nms_iou)
    idx = np.array(idx).reshape(-1)[:args.max_det]
    coefs, b = pred[idx, 4 + NC:], boxes[idx]
    masks = np.zeros((len(idx), 640, 640), bool)
    if not args.fastmask:
        m = 1 / (1 + np.exp(-(coefs @ protos.reshape(32, -1))))       # sigmoïde, image entière
        m = m.reshape(-1, 160, 160)
        for k in range(len(idx)):
            full = cv2.resize(m[k], (640, 640), interpolation=INTERP) > args.mask_thr
            x0, y0 = max(0, int(b[k, 0])), max(0, int(b[k, 1]))
            x1, y1 = int(b[k, 0] + b[k, 2]), int(b[k, 1] + b[k, 3])
            masks[k, y0:y1, x0:x1] = full[y0:y1, x0:x1]
    else:
        # Rapide : on ne calcule le masque que dans la boîte (en 160x160), puis on l'agrandit à la taille de la boîte
        for k in range(len(idx)):
            x0, y0 = max(0, int(b[k, 0])), max(0, int(b[k, 1]))
            x1, y1 = min(640, int(b[k, 0] + b[k, 2])), min(640, int(b[k, 1] + b[k, 3]))
            if x1 <= x0 or y1 <= y0:
                continue
            # zone 160x160 qui couvre la boîte (+1 pixel de marge pour l'interpolation)
            px0, py0 = max(0, x0 // 4 - 1), max(0, y0 // 4 - 1)
            px1, py1 = min(160, -(-x1 // 4) + 1), min(160, -(-y1 // 4) + 1)
            sub = coefs[k] @ protos[:, py0:py1, px0:px1].reshape(32, -1)
            sub = (1 / (1 + np.exp(-sub))).reshape(py1 - py0, px1 - px0).astype(np.float32)
            # même interpolation que l'image entière : on agrandit la zone x4 puis on découpe la boîte
            big = cv2.resize(sub, ((px1 - px0) * 4, (py1 - py0) * 4), interpolation=INTERP) > args.mask_thr
            masks[k, y0:y1, x0:x1] = big[y0 - py0 * 4:y1 - py0 * 4, x0 - px0 * 4:x1 - px0 * 4]
    return cls[idx], conf[idx], b, masks


def infer(path):
    """Mode séquentiel : lecture -> réseau -> post-traitement. -> (ms réseau, nb objets, résultat)"""
    o0, o1, t_net = net_run(pre(path))
    r = post(o0, o1)
    return t_net, len(r[0]), r


# --- Déroulé ---------------------------------------------------------------------------------
proc = psutil.Process()
th = threading.Thread(target=sampler, daemon=True)
th.start()
print("Repos %.0f s (mesure de la puissance au repos)..." % args.idle, flush=True)
time.sleep(args.idle)
phase[0] = "chauffe"
t_warm = time.perf_counter()
for i in range(args.warmup):                     # chauffe : exclue de toutes les statistiques
    infer(files[i % len(files)])
warmup_ms = round((time.perf_counter() - t_warm) * 1000, 1)
phase[0] = "bench"
rows = []
preds = {}


def keep_pred(path, r):
    if args.save_preds:
        cls, conf, boxes, masks = r
        objs = []
        for c, s, m in zip(cls, conf, masks):        # masque stocké recadré à sa zone non vide (fichier léger)
            ys, xs = np.where(m)
            if len(ys) == 0:
                continue
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            objs.append((int(c), float(s), (int(y0), int(x0), int(y1), int(x1)), np.packbits(m[y0:y1, x0:x1])))
        preds[os.path.basename(path)] = objs


t_start = time.time()
if not args.pipeline:
    i = 0
    while (time.time() - t_start < args.duration) if args.duration else (i < args.n):
        t0 = time.perf_counter()
        path = files[i % len(files)]
        t_net, nobj, r = infer(path)
        t_e2e = (time.perf_counter() - t0) * 1000
        rows.append((time.time() - t_start, t_net, t_e2e, nobj))
        keep_pred(path, r)
        i += 1
else:
    # Pipeline à 3 étages : [lecture+prétraitement] -> [réseau] -> [post-traitement], files de profondeur --qdepth.
    # La latence d'une image = de sa lecture jusqu'à la fin de son post-traitement (comme le jury).
    import queue
    q_in, q_out = queue.Queue(maxsize=args.qdepth), queue.Queue(maxsize=args.qdepth)
    done = threading.Event()

    def producer():
        i = 0
        while not done.is_set():
            path = files[i % len(files)]
            t0 = time.perf_counter()
            q_in.put((path, t0, pre(path)))
            i += 1

    def consumer():
        while True:
            item = q_out.get()
            if item is None:
                return
            path, t0, o0, o1, t_net = item
            r = post(o0, o1)
            rows.append((time.time() - t_start, t_net, (time.perf_counter() - t0) * 1000, len(r[0])))
            keep_pred(path, r)

    tp = threading.Thread(target=producer, daemon=True)
    tc = threading.Thread(target=consumer, daemon=True)
    tp.start()
    tc.start()
    n_sent = 0
    while (time.time() - t_start < args.duration) if args.duration else (n_sent < args.n):
        path, t0, x = q_in.get()
        o0, o1, t_net = net_run(x)
        q_out.put((path, t0, o0, o1, t_net))
        n_sent += 1
    done.set()
    q_out.put(None)
    tc.join()
t_bench = time.time() - t_start
phase[0] = "fin"
rss_mb = proc.memory_info().rss / 1e6
time.sleep(1)
stop.set()
th.join()

if args.save_preds:
    import pickle
    with open(args.save_preds, "wb") as f:
        pickle.dump(preds, f)

# --- Écriture -----------------------------------------------------------------------------------
with open(os.path.join(out, "latences.csv"), "w") as f:
    f.write("t_s,ms_reseau,ms_bout_en_bout,nb_objets\n")
    f.writelines("%.3f,%.2f,%.2f,%d\n" % r for r in rows)
with open(os.path.join(out, "capteurs.csv"), "w") as f:
    f.write("t_s,watts_pmic,temp_c,throttled,phase\n")
    f.writelines("%.2f,%.3f,%.1f,%s,%s\n" % (t - t_start, w, c, th_, p) for t, w, c, th_, p in samples)


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))]


net_ms = [r[1] for r in rows]
e2e_ms = [r[2] for r in rows]
w_idle = [s[1] for s in samples if s[4] == "repos"]
w_bench = [s[1] for s in samples if s[4] == "bench"]
p_idle = statistics.mean(w_idle) if w_idle else float("nan")
p_bench = statistics.mean(w_bench) if w_bench else float("nan")
p_net = p_bench - p_idle
fps = len(rows) / t_bench
fps_t = {}                                       # FPS par tranche de 10 s (montre le bridage)
for r in rows:
    fps_t[int(r[0] // 10) * 10] = fps_t.get(int(r[0] // 10) * 10, 0) + 1
bench_samples = [s for s in samples if s[4] == "bench"]
summary = {
    "nom": name, "pipeline": bool(args.pipeline), "fastmask": bool(args.fastmask),
    "options_ncnn": {"winograd": args.winograd, "sgemm": args.sgemm, "packing": args.packing, "fp16": args.fp16,
                     "powersave": args.powersave, "blocktime": args.blocktime, "cv_threads": args.cv_threads,
                     "fp16_arith": args.fp16_arith, "lightmode": args.lightmode, "pool": args.pool,
                     "local_pool": args.local_pool, "omp_wait_policy": os.environ.get("OMP_WAIT_POLICY", "défaut"),
                     "affinite": os.environ.get("GRN_AFFINITY", "tous"), "vulkan": args.vulkan, "vulkan_actif": bool(BACKEND == "ncnn" and net.opt.use_vulkan_compute), "bf16": args.bf16},
    "post_traitement": {"conf": args.conf, "nms_iou": args.nms_iou, "max_det": args.max_det,
                        "mask_thr": args.mask_thr, "interp": args.interp}, "backend": BACKEND, "modele": os.path.basename(os.path.normpath(args.model)), "threads": args.threads, "fp16": bool(args.fp16), "images": len(set(files)),
    "inferences": len(rows), "duree_s": round(t_bench, 1),
    "chauffe": {"inferences": args.warmup, "duree_ms": warmup_ms},
    "taille_modele_Mo": round(model_mb, 2), "ram_rss_Mo": round(rss_mb, 1),
    "latence_reseau_ms": {"moyenne": round(statistics.mean(net_ms), 1), "p50": round(pct(net_ms, .5), 1),
                          "p95": round(pct(net_ms, .95), 1)},
    "latence_bout_en_bout_ms": {"moyenne": round(statistics.mean(e2e_ms), 1), "p50": round(pct(e2e_ms, .5), 1),
                                "p95": round(pct(e2e_ms, .95), 1)},
    "fps_bout_en_bout": round(fps, 2),
    "puissance_W": {"repos": round(p_idle, 2), "bench": round(p_bench, 2), "nette": round(p_net, 2),
                    "source": "PMIC Pi 5 (somme des rails, hors pertes de l'alimentation et périphériques USB)"},
    "energie_J_par_image_nette": round(p_net / fps, 3) if fps else None,
    "fps_par_watt_net": round(fps / p_net, 2) if p_net and p_net > 0 else None,
    "fps_par_watt_total": round(fps / p_bench, 2) if p_bench and p_bench > 0 else None,
    "temperature_max_c": max((s[2] for s in bench_samples), default=None),
    "throttled_vus": sorted({s[3] for s in bench_samples}),
    "fps_par_tranche_10s": {str(k): round(v / max(1e-6, min(10, t_bench - k)), 2) for k, v in sorted(fps_t.items())},
}
def sans_nan(x):   # JSON valide : NaN -> null (ex. pas de vcgencmd)
    if isinstance(x, dict):
        return {k: sans_nan(v) for k, v in x.items()}
    if isinstance(x, list):
        return [sans_nan(v) for v in x]
    return None if isinstance(x, float) and x != x else x


summary = sans_nan(summary)
with open(os.path.join(out, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print(json.dumps(summary, indent=2, ensure_ascii=False))
