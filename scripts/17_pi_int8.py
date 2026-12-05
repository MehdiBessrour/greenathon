# -*- coding: utf-8 -*-
"""
17_pi_int8.py — Version NCNN INT8 du modèle sur la Raspberry Pi 5 (à lancer APRÈS la compilation des outils
NCNN par l'équipe : bash ~/grn/build_ncnn_tools.sh).

  1) calibration ncnn2table sur 200 images du TRAIN (jamais val ni test), entrée 640x640, RGB/255 ;
  2) conversion ncnn2int8 -> ~/grn/<modèle>_int8/ ;
  3) précision : mAP50-95 masques sur les 150 images de VALIDATION, prédictions faites SUR LA PI
     (même décodage que la démo), FP16 vs INT8 ;
  4) vitesse/énergie : protocole jury (150 images de validation, chauffe, repos), FP16 vs INT8, mêmes réglages.
Règle : on garde l'INT8 seulement si perte de mAP <= 0,01 ET p95 amélioré de plus de 10 %.
Dans ce cas pi_tuner_best.yaml est mis à jour (model_dir), sinon rien ne change.
Usage :  python work/scripts/17_pi_int8.py [--model model_ncnn_yolo26]
"""
import argparse
import contextlib
import io
import json
import os
import pickle
import random
import subprocess

import cv2
import numpy as np
from pycocotools import mask as mu
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT = os.path.join(WORK, "pi_a_copier")
OUT = os.path.join(WORK, "runs_pi_int8")
PI = "host@10.123.72.142"
KEY = os.path.expanduser("~/.ssh/id_ed25519_pi")
SSH = ["ssh", "-n", "-i", KEY, "-o", "BatchMode=yes", PI]
SCP = ["scp", "-q", "-i", KEY]
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="model_ncnn_yolo26")
args = ap.parse_args()
os.makedirs(OUT, exist_ok=True)


def ssh(cmd, timeout=3600):
    r = subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=timeout)
    return r.stdout + r.stderr


# --- 0) outils compilés par l'équipe ? ------------------------------------------------------------
tools = ssh("for d in ~/grn/ncnn_tools ~/grn/tools/ncnn/build/tools/quantize; do "
            "[ -x $d/ncnn2table ] && [ -x $d/ncnn2int8 ] && echo $d && break; done").strip()
if not tools:
    raise SystemExit("Outils ncnn2table/ncnn2int8 introuvables sur la Pi : lancer d'abord bash ~/grn/build_ncnn_tools.sh")
print("Outils NCNN :", tools)

# --- 1) 200 images du TRAIN pour la calibration (originales, graine 42) -----------------------------
TRAIN = os.path.join(WORK, "data", "balanced", "train", "images")
calib = sorted(random.Random(42).sample(sorted(f for f in os.listdir(TRAIN) if "__aug_" not in f), 200))
cdir = os.path.join(OUT, "calib_train")
os.makedirs(cdir, exist_ok=True)
for f in calib:
    if not os.path.exists(os.path.join(cdir, f)):
        os.link(os.path.join(TRAIN, f), os.path.join(cdir, f))
subprocess.run(["rsync", "-a", "--delete", "-e", "ssh -i " + KEY, cdir + "/", PI + ":/home/host/grn/calib_train/"], check=True)
M, MI = args.model, args.model + "_int8"
print(ssh(f"cd ~/grn && ls calib_train/*.jpg > calib_train.txt && mkdir -p {MI} && "
          f"{tools}/ncnn2table {M}/model.ncnn.param {M}/model.ncnn.bin calib_train.txt {MI}/model.table "
          f"mean=[0,0,0] norm=[0.003921569,0.003921569,0.003921569] shape=[640,640,3] pixel=RGB thread=4 method=kl "
          f"> {MI}/ncnn2table.log 2>&1; tail -2 {MI}/ncnn2table.log; "
          f"{tools}/ncnn2int8 {M}/model.ncnn.param {M}/model.ncnn.bin {MI}/model.ncnn.param {MI}/model.ncnn.bin {MI}/model.table; "
          f"ls -la {MI}"))

# --- 2) Précision (VAL, prédictions sur la Pi) + vitesse ------------------------------------------------
cfg = "--config pi_tuner_best.yaml" if "pi_tuner_best.yaml" in ssh("ls ~/grn") else ""
VAL = os.path.join(WORK, "data", "balanced", "val")
res = {}
for tag, mdir in (("fp16", M), ("int8", MI)):
    name = "int8cmp_" + tag
    ssh(f"cd ~/grn && P=$(pgrep -f '[l]ive/live_server.py'); [ -n \"$P\" ] && kill -TERM $P; "
        f"~/grn/venv/bin/python bench_pi.py --model {mdir} --images images_val --n 150 --idle 15 --warmup 20 --fastmask 1 "
        f"{cfg} --model {mdir} --save_preds /tmp/{name}.pkl --name {name} --out resultats/{name} > /dev/null 2>&1")
    d = os.path.join(OUT, tag)
    os.makedirs(d, exist_ok=True)
    subprocess.run(SCP + [f"{PI}:/home/host/grn/resultats/{name}/summary.json", d + "/summary.json"], check=True)
    subprocess.run(SCP + [f"{PI}:/tmp/{name}.pkl", d + "/preds.pkl"], check=True)
    res[tag] = {"summary": json.load(open(d + "/summary.json")), "pkl": d + "/preds.pkl"}

# vérité COCO des images de validation utilisées
files = sorted(os.listdir(os.path.join(KIT, "images_val")))
gt = {"images": [], "annotations": [], "categories": [{"id": i + 1, "name": str(i)} for i in range(7)]}
fid, aid = {}, 1
for i, f in enumerate(files, 1):
    fid[f] = i
    gt["images"].append({"id": i, "file_name": f, "width": 640, "height": 640})
    for l in open(os.path.join(VAL, "labels", f.rsplit(".", 1)[0] + ".txt")):
        v = l.split()
        if v:
            pts = np.array([float(x) for x in v[1:]]).reshape(-1, 2) * 640
            m = np.zeros((640, 640), np.uint8)
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
            gt["annotations"].append({"id": aid, "image_id": i, "category_id": int(v[0]) + 1, "iscrowd": 0,
                                      "segmentation": [pts.flatten().tolist()], "area": float(m.sum()),
                                      "bbox": list(cv2.boundingRect(np.round(pts).astype(np.int32)))})
            aid += 1
json.dump(gt, open(os.path.join(OUT, "coco_val_gt.json"), "w"))
with contextlib.redirect_stdout(io.StringIO()):
    cg = COCO(os.path.join(OUT, "coco_val_gt.json"))
for tag in res:
    out = []
    for f, objs in pickle.load(open(res[tag]["pkl"], "rb")).items():
        for c, s, (y0, x0, y1, x1), packed in objs:
            m = np.zeros((640, 640), np.uint8)
            m[y0:y1, x0:x1] = np.unpackbits(packed)[:(y1 - y0) * (x1 - x0)].reshape(y1 - y0, x1 - x0)
            r = mu.encode(np.asfortranarray(m))
            r["counts"] = r["counts"].decode()
            out.append({"image_id": fid[f], "category_id": c + 1, "segmentation": r, "score": s})
    with contextlib.redirect_stdout(io.StringIO()):
        e = COCOeval(cg, cg.loadRes(out), "segm")
        e.evaluate(); e.accumulate(); e.summarize()
    res[tag]["map"] = float(e.stats[0])

f16, i8 = res["fp16"], res["int8"]
d_map = f16["map"] - i8["map"]
p16, p8 = f16["summary"]["latence_bout_en_bout_ms"]["p95"], i8["summary"]["latence_bout_en_bout_ms"]["p95"]
gain = (p16 - p8) / p16
keep = d_map <= 0.01 and gain > 0.10
report = {"modele": M, "fp16": {"val_mAP50_95": f16["map"], "p95": p16, "fps": f16["summary"]["fps_bout_en_bout"],
                                "j_img": f16["summary"]["energie_J_par_image_nette"]},
          "int8": {"val_mAP50_95": i8["map"], "p95": p8, "fps": i8["summary"]["fps_bout_en_bout"],
                   "j_img": i8["summary"]["energie_J_par_image_nette"]},
          "perte_mAP": d_map, "gain_p95": gain, "int8_retenu": keep,
          "regle": "INT8 gardé si perte de mAP val <= 0,01 ET p95 amélioré de plus de 10 %"}
json.dump(report, open(os.path.join(OUT, "int8_report.json"), "w"), indent=2, ensure_ascii=False)
print(json.dumps(report, indent=2, ensure_ascii=False))
if keep:
    p = os.path.join(KIT, "pi_tuner_best.yaml")
    lines = [l for l in open(p) if not l.startswith("model_dir:")] if os.path.exists(p) else []
    lines.insert(2 if len(lines) >= 2 else 0, "model_dir: %s\n" % MI)
    open(p, "w").writelines(lines)
    subprocess.run(SCP + [p, PI + ":/home/host/grn/pi_tuner_best.yaml"], check=True)
    print("INT8 RETENU : pi_tuner_best.yaml mis à jour (model_dir: %s)" % MI)
else:
    print("INT8 NON retenu : on garde le FP16")
