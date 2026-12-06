# -*- coding: utf-8 -*-
"""
12_build_dashboard.py — construit work/dashboard/tuner.html (fichier unique, hors ligne)
en y intégrant toutes les données actuelles :
  - work/runs/*/record.json (+ args.yaml = hyperparamètres réels d'Ultralytics)
  - work/reports/pi_results/*/summary.json (mesures Raspberry Pi 5 rapatriées)
  - work/reports/p5_quant.csv (précision de chaque format d'export)
Usage :  python3 work/scripts/12_build_dashboard.py
(appelé automatiquement à la fin de chaque run de la file GPU)
"""
import csv
import datetime
import glob
import json
import os

import yaml

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TPL = os.path.join(WORK, "dashboard", "tuner_template.html")
OUT = os.path.join(WORK, "dashboard", "tuner.html")

runs = []
for f in sorted(glob.glob(os.path.join(WORK, "runs", "*", "record.json"))):
    name = os.path.basename(os.path.dirname(f))
    if name == "smoke":
        continue
    try:
        r = json.load(open(f))
    except Exception:
        continue
    r.setdefault("name", name)
    a = os.path.join(os.path.dirname(f), "args.yaml")
    if os.path.exists(a):
        try:
            r["args"] = yaml.safe_load(open(a))
        except Exception:
            pass
    # On allège : les métriques par epoch utiles au tableau seulement
    r["epochs"] = [{k: e[k] for k in ("epoch", "time", "metrics/mAP50-95(M)", "metrics/mAP50(M)") if k in e}
                   for e in r.get("epochs", [])]
    r.pop("best", None)
    runs.append(r)

pi = []
for f in sorted(glob.glob(os.path.join(WORK, "reports", "pi_results", "*", "summary.json"))):
    try:
        pi.append(json.load(open(f)))
    except Exception:
        pass

quant = []
q = os.path.join(WORK, "reports", "p5_quant.csv")
if os.path.exists(q):
    for row in csv.DictReader(open(q)):
        row.setdefault("run", "baseline_s0")
        quant.append(row)

tune = None
tp = os.path.join(WORK, "runs", "tune_summary.json")
if os.path.exists(tp):
    try:
        tune = json.load(open(tp))
    except Exception:
        pass

pitune = None
pp = os.path.join(WORK, "runs_pi_tuner", "pi_tuner_summary.json")
if os.path.exists(pp):
    try:
        pitune = json.load(open(pp))
    except Exception:
        pass

pitune2 = None
pp2 = os.path.join(WORK, "runs_pi_tuner_r2", "pi_tuner_r2_summary.json")
if os.path.exists(pp2):
    try:
        pitune2 = json.load(open(pp2))
    except Exception:
        pass

data = {"runs": runs, "pi": pi, "quant": quant, "tune": tune, "pitune": pitune, "pitune2": pitune2,
        "generated": datetime.datetime.now().strftime("%d/%m/%Y %H:%M")}
html = open(TPL, encoding="utf-8").read()
start, end = html.index("/*__DATA__*/"), html.index("/*__END__*/")
payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
html = html[:start] + "/*__DATA__*/" + payload + html[end:]
with open(OUT, "w", encoding="utf-8") as f:
    f.write(html)
print("Tableau de bord : %s (%d runs, %d mesures Pi, %.0f Ko)" % (OUT, len(runs), len(pi), os.path.getsize(OUT) / 1024))
