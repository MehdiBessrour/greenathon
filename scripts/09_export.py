# -*- coding: utf-8 -*-
"""
09_export.py — P5 : export du modèle pour le téléphone (Redmi 10 2022) + mesure de la perte de précision.

Tout se fait sur CPU (le GPU est réservé aux entraînements).
Exports (dossier work/export/<nom>/) :
  - ONNX FP32 (opset 12 : opset ancien et bien supporté par les outils NCNN / mobiles)
  - NCNN FP32 et NCNN FP16 (via PNNX, ce qu'utilise Ultralytics)
  - ONNX INT8 (quantification statique, calibration sur 200 images du TRAIN)
    -> Ultralytics 8.4.227 ne propose PAS d'INT8 pour NCNN (seulement FP32 / FP16) ;
       l'INT8 ONNX sert à mesurer la perte due à l'INT8 ; pour NCNN INT8 il faut les outils
       ncnn2table + ncnn2int8 du SDK NCNN.
Puis évaluation mAP masques sur le split test (CPU) de chaque version.

Sorties : work/reports/p5_quant.csv  et  work/export/<nom>/export_info.json
Usage :  python work/scripts/09_export.py work/runs/baseline_s0/weights/best.pt [--subset 0]
"""
import argparse
import csv
import json
import os
import random
import shutil
import time

import yaml
from ultralytics import YOLO

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("weights")
ap.add_argument("--subset", type=int, default=0, help="0 = tout le test ; sinon N images fixes (graine 42)")
args = ap.parse_args()

run_name = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(args.weights))))
OUT = os.path.join(WORK, "export", run_name)
os.makedirs(OUT, exist_ok=True)
pt = os.path.join(OUT, run_name + ".pt")
shutil.copy2(args.weights, pt)          # on exporte une copie : le run d'origine reste propre
DATA = os.path.join(WORK, "data", "balanced")
with open(os.path.join(DATA, "data.yaml")) as f:
    dcfg = yaml.safe_load(f)

# --- Fichier de calibration INT8 : 200 images du train (originales, pas les copies augmentées) ----
rnd = random.Random(42)
train_imgs = sorted(f for f in os.listdir(os.path.join(DATA, "train", "images")) if "__aug_" not in f)
calib = [os.path.join(DATA, "train", "images", f) for f in rnd.sample(train_imgs, 200)]
calib_dir = os.path.join(WORK, "data", "calib")
os.makedirs(calib_dir, exist_ok=True)
with open(os.path.join(calib_dir, "calib_200.txt"), "w") as f:
    f.write("\n".join(calib) + "\n")
with open(os.path.join(calib_dir, "data.yaml"), "w") as f:
    yaml.safe_dump({"path": calib_dir, "train": "calib_200.txt", "val": "calib_200.txt",
                    "nc": dcfg["nc"], "names": dcfg["names"]}, f, sort_keys=False)

# --- Données d'évaluation (test complet ou sous-ensemble fixe) ---------------------------------
eval_yaml = os.path.join(DATA, "data.yaml")
split = "test"
if args.subset:
    test_imgs = sorted(os.listdir(os.path.join(DATA, "test", "images")))
    sub = sorted(random.Random(42).sample(test_imgs, args.subset))
    sub_txt = os.path.join(calib_dir, "test_subset_%d.txt" % args.subset)
    with open(sub_txt, "w") as f:
        f.write("\n".join(os.path.join(DATA, "test", "images", s) for s in sub) + "\n")
    eval_yaml = os.path.join(calib_dir, "test_subset.yaml")
    with open(eval_yaml, "w") as f:
        yaml.safe_dump({"path": calib_dir, "train": sub_txt, "val": sub_txt, "test": sub_txt,
                        "nc": dcfg["nc"], "names": dcfg["names"]}, f, sort_keys=False)


def size_mb(p):
    if os.path.isdir(p):
        return sum(os.path.getsize(os.path.join(p, f)) for f in os.listdir(p)
                   if f.endswith((".bin", ".param", ".onnx")))
    return os.path.getsize(p)


# --- Exports ---------------------------------------------------------------------------------
model = YOLO(pt)
from ultralytics.utils.torch_utils import get_flops, get_num_params
n_params = get_num_params(model.model)          # nombre de paramètres
gflops = get_flops(model.model, 640)              # GFLOPs pour une image 640x640
n_layers = len(list(model.model.modules()))
exports = {"pytorch_fp32": pt}

def export(name, **kw):
    t = time.time()
    f = YOLO(pt).export(imgsz=640, device="cpu", **kw)
    # Ultralytics reconnaît un modèle NCNN à la fin du nom de dossier : "_ncnn_model"
    dst = os.path.join(OUT, name + (".onnx" if str(f).endswith(".onnx") else "_ncnn_model"))
    if os.path.exists(dst):
        shutil.rmtree(dst) if os.path.isdir(dst) else os.remove(dst)
    shutil.move(f, dst)
    exports[name] = dst
    print("export %-12s %6.1f Mo  (%.0f s)" % (name, size_mb(dst) / 1e6, time.time() - t), flush=True)

export("onnx_fp32", format="onnx", opset=12, simplify=True)
export("ncnn_fp32", format="ncnn")
export("ncnn_fp16", format="ncnn", quantize=16)
try:
    export("onnx_int8", format="onnx", opset=13, simplify=True, quantize=8,
           data=os.path.join(calib_dir, "data.yaml"))
except Exception as e:   # on garde les autres résultats si l'INT8 échoue
    print("!!! export ONNX INT8 impossible :", str(e)[:300])

# --- Évaluation sur CPU -----------------------------------------------------------------------
rows = []
for name, path in exports.items():
    t = time.time()
    m = YOLO(path, task="segment").val(data=eval_yaml, split=split, imgsz=640, batch=1, device="cpu",
                                       plots=False, verbose=False, project=OUT, name="val_" + name,
                                       exist_ok=True)
    rows.append({"modele": name, "taille_Mo": round(size_mb(path) / 1e6, 2),
                 "mask_mAP50_95": round(float(m.seg.map), 4), "mask_mAP50": round(float(m.seg.map50), 4),
                 "box_mAP50_95": round(float(m.box.map), 4),
                 "ms_par_image_cpu_pc": round(sum(m.speed.values()), 1),
                 "images_eval": "test complet" if not args.subset else "%d images test (graine 42)" % args.subset})
    print(rows[-1], "(%.0f s)" % (time.time() - t), flush=True)
ref = rows[0]["mask_mAP50_95"]
for r in rows:
    r["perte_vs_fp32_points"] = round(100 * (ref - r["mask_mAP50_95"]), 2)

with open(os.path.join(WORK, "reports", "p5_quant.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
info = {"run": run_name, "params": int(n_params), "gflops_640": round(float(gflops), 2),
        "layers": int(n_layers), "exports": {k: {"path": v, "MB": round(size_mb(v) / 1e6, 2)} for k, v in exports.items()},
        "eval": rows, "note_int8_ncnn": "Ultralytics 8.4.227 : NCNN = FP32/FP16 seulement (pas d'INT8). "
        "INT8 mesuré via ONNX (onnxruntime, calibration 200 images train)."}
with open(os.path.join(OUT, "export_info.json"), "w") as f:
    json.dump(info, f, indent=2, ensure_ascii=False)
print("\nParamètres : %d | GFLOPs (640) : %.1f" % (n_params, gflops))
for r in rows:
    print("%-13s %6.2f Mo  mAP50-95 masques %.4f  (perte %.2f pts)  %.0f ms/img" %
          (r["modele"], r["taille_Mo"], r["mask_mAP50_95"], r["perte_vs_fp32_points"], r["ms_par_image_cpu_pc"]))
