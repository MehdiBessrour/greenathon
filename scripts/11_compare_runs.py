# -*- coding: utf-8 -*-
"""
11_compare_runs.py — Tableau comparatif de tous les runs évalués (lit work/runs/*/record.json).

Pour chaque run : mAP50-95 / mAP50 masques, mIoU, rappel petits déchets, fausses alarmes/image (val et test).
Les runs baseline_s0/s1/s2 (mêmes réglages, graines différentes) donnent une moyenne ± écart-type :
c'est la « marge de bruit » pour juger si une méthode (SAM 2, YOLO26) apporte vraiment quelque chose.
Sortie : work/reports/compare_runs.csv
Usage :  python work/scripts/11_compare_runs.py
"""
import csv
import glob
import json
import os
import statistics

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = []
for f in sorted(glob.glob(os.path.join(WORK, "runs", "*", "record.json"))):
    r = json.load(open(f))
    run = os.path.basename(os.path.dirname(f))
    if run == "smoke" or "eval" not in r:
        continue
    row = {"run": run, "best_epoch": r.get("best_epoch"), "epochs": len(r.get("epochs", []))}
    for sp in ("val", "test"):
        e = r["eval"].get(sp)
        if not e:
            continue
        s = e["small_litter"]
        row.update({sp + "_mAP50_95": e["mask_mAP50_95"], sp + "_mAP50": e["mask_mAP50"], sp + "_mIoU": e["mIoU"],
                    sp + "_petits_rappel": s["small_recall"], sp + "_fausses_alarmes_img": s["false_alarms_per_image"]})
    rows.append(row)

keys = ["test_mAP50_95", "test_mAP50", "test_mIoU", "test_petits_rappel", "test_fausses_alarmes_img",
        "val_mAP50_95", "val_mIoU"]
base = [r for r in rows if r["run"].startswith("baseline_s")]
if len(base) >= 2:
    for name, fn in (("baseline_moyenne", statistics.mean), ("baseline_ecart_type", statistics.stdev)):
        rows.append({"run": name, **{k: fn([b[k] for b in base if k in b]) for k in keys}})

cols = ["run", "best_epoch", "epochs"] + keys + ["val_mAP50", "val_petits_rappel", "val_fausses_alarmes_img"]
with open(os.path.join(WORK, "reports", "compare_runs.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)

print("%-20s %8s %8s %8s %8s %8s | %8s %8s" % ("run", "mAP5095", "mAP50", "mIoU", "petits", "FA/img", "val5095", "valmIoU"))
for r in rows:
    v = [r.get(k) for k in keys]
    print("%-20s " % r["run"] + " ".join("%8.3f" % x if isinstance(x, float) else "%8s" % "-" for x in v))
