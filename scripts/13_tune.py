# -*- coding: utf-8 -*-
"""
13_tune.py — Mini-tuning des hyperparamètres avec Optuna (TPE), objectif = mAP50-95 masques sur la VAL.
Le test n'est JAMAIS utilisé.

  - essai 0 = réglages par défaut (référence) ; puis N essais proposés par TPE ;
  - chaque essai = 05_train.py sur 10 epochs (config YAML générée dans work/configs/tune/) ;
    chaque essai a donc son propre work/runs/tune_tXX/record.json (paramètres + courbe val) ;
  - données : la variante (baseline ou sam2) qui a la meilleure moyenne VAL au moment du lancement ;
  - réglages communs aux essais : optimizer=SGD (comme les vrais runs de 60/120 epochs, où « auto » choisit SGD),
    close_mosaic=2 (sinon, sur 10 epochs, la mosaïque serait coupée tout le temps).
Sortie : work/runs/tune_summary.json (tous les essais, meilleur essai, référence) lu par le tableau de bord.
Usage :  python work/scripts/13_tune.py [--trials 12] [--epochs 10]
"""
import argparse
import glob
import json
import os
import re
import statistics
import subprocess
import sys
import time

import optuna
import yaml

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(WORK)
ap = argparse.ArgumentParser()
ap.add_argument("--trials", type=int, default=12, help="essais TPE (en plus de la référence)")
ap.add_argument("--epochs", type=int, default=10)
args = ap.parse_args()


def val_means():
    """Moyenne VAL (mAP50-95 masques) des graines de chaque variante de données."""
    groups = {"baseline": r"^baseline_s\d+$", "sam2": r"^sam2_s\d+$", "sam2_strict": r"^sam2_strict_s\d+$", "sam2cp": r"^sam2cp_s\d+$"}
    out = {}
    for g, pat in groups.items():
        v = []
        for f in glob.glob(os.path.join(WORK, "runs", "*", "record.json")):
            if re.match(pat, os.path.basename(os.path.dirname(f))):
                try:
                    v.append(json.load(open(f))["eval"]["val"]["mask_mAP50_95"])
                except Exception:
                    pass
        if v:
            out[g] = statistics.mean(v)
    return out


MEANS = val_means()
VARIANT = max(MEANS, key=MEANS.get) if MEANS else "baseline"
DATA = {"baseline": "work/data/balanced/data.yaml", "sam2": "work/data/balanced_sam2/data.yaml",
        "sam2_strict": "work/data/balanced_sam2_strict/data.yaml", "sam2cp": "work/data/balanced_sam2cp/data.yaml"}[VARIANT]
print("Variante : %s (val moyennes : %s)" % (VARIANT, ", ".join("%s=%.4f" % kv for kv in MEANS.items())), flush=True)

BASE = {"model": "yolo11n-seg.pt", "data": DATA, "epochs": args.epochs, "imgsz": 640, "batch": 8,
        "batch_fallback": [4, 2], "seed": 0, "device": 0, "workers": 4, "patience": 100,
        "optimizer": "SGD", "close_mosaic": 2, "plots": False}
DEFAULTS = {"lr0": 0.01, "weight_decay": 0.0005, "mosaic": 1.0, "copy_paste": 0.0, "scale": 0.5,
            "fliplr": 0.5, "flipud": 0.0, "cls": 0.5}
CFG_DIR = os.path.join(WORK, "configs", "tune")
os.makedirs(CFG_DIR, exist_ok=True)
SUMMARY = os.path.join(WORK, "runs", "tune_summary.json")
trials_log = []


def run_trial(trial):
    hp = {
        "lr0": trial.suggest_float("lr0", 1e-4, 2e-2, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-4, 1e-3, log=True),
        "mosaic": trial.suggest_float("mosaic", 0.5, 1.0),
        "copy_paste": trial.suggest_float("copy_paste", 0.0, 0.5),
        "scale": trial.suggest_float("scale", 0.2, 0.7),
        "fliplr": trial.suggest_float("fliplr", 0.0, 0.5),
        "flipud": trial.suggest_float("flipud", 0.0, 0.5),
        "cls": trial.suggest_float("cls", 0.3, 1.5),
    }
    name = "tune_t%02d" % trial.number
    cfg = dict(BASE, name=name, **{k: round(v, 6) for k, v in hp.items()})
    p = os.path.join(CFG_DIR, name + ".yaml")
    with open(p, "w") as f:
        f.write("# Essai de mini-tuning %d (%s) — généré par 13_tune.py\n" % (trial.number,
                "RÉFÉRENCE : réglages par défaut" if trial.number == 0 else "proposé par Optuna TPE"))
        yaml.safe_dump(cfg, f, sort_keys=False)
    t0 = time.time()
    rc = subprocess.run([sys.executable, os.path.join(WORK, "scripts", "05_train.py"), p], cwd=ROOT,
                        stdout=open(os.path.join(WORK, "runs", name + "_train.log"), "w"), stderr=subprocess.STDOUT).returncode
    rec_p = os.path.join(WORK, "runs", name, "record.json")
    val = 0.0
    if rc == 0 and os.path.exists(rec_p):
        rec = json.load(open(rec_p))
        val = max((e.get("metrics/mAP50-95(M)", 0) for e in rec.get("epochs", [])), default=0.0)
        rec["tune"] = {"trial": trial.number, "reference": trial.number == 0, "params": hp,
                       "objective_val_mask_mAP50_95": val, "variant": VARIANT,
                       "fixed": {"optimizer": "SGD", "close_mosaic": 2, "epochs": args.epochs}}
        json.dump(rec, open(rec_p, "w"), indent=2, ensure_ascii=False)
    trials_log.append({"trial": trial.number, "name": name, "reference": trial.number == 0, "params": hp,
                       "val_mask_mAP50_95": val, "ok": rc == 0, "minutes": round((time.time() - t0) / 60, 1)})
    best = max(trials_log, key=lambda t: t["val_mask_mAP50_95"])
    json.dump({"variant": VARIANT, "epochs": args.epochs, "defaults": DEFAULTS, "trials": trials_log,
               "best": best, "reference": trials_log[0]}, open(SUMMARY, "w"), indent=2, ensure_ascii=False)
    print("essai %d : val mAP50-95 masques = %.4f (%s)" % (trial.number, val, name), flush=True)
    return val


study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42),
                            study_name="coastal_seg_minituning")
study.enqueue_trial(DEFAULTS)                          # essai 0 = référence par défaut
study.optimize(run_trial, n_trials=args.trials + 1)
s = json.load(open(SUMMARY))
print("Référence %.4f | meilleur essai %d : %.4f" % (s["reference"]["val_mask_mAP50_95"], s["best"]["trial"],
                                                     s["best"]["val_mask_mAP50_95"]))
