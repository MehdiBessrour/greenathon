#!/bin/bash
# jury_bouton.sh — lancé par le bouton « Mesure officielle (jury) » de la démo (live_server.py, /api/jury).
# Exclusion mutuelle : jury.sh arrête la démo (segmentation en direct + Live Monitor) avant de mesurer ;
# pendant la mesure, bench_pi.py tourne, donc le Lab API / n8n ne lance aucune mesure. Ensuite la démo reprend toute seule.
cd "$(dirname "$0")"
R=resultats/jury_bouton.json
T0=$(date +%s)
echo "{\"etat\": \"en cours\", \"debut\": $T0}" > $R
bash jury.sh > resultats/jury_bouton.txt 2>&1
RC=$?
python3 - "$R" "$T0" "$RC" <<'PY'
import json, re, sys
R, t0, rc = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
txt = open("resultats/jury_bouton.txt", encoding="utf-8", errors="replace").read()
m = re.search(r"Détails : (\S+summary\.json)", txt)
s = json.load(open(m.group(1))) if m else None
sc = re.search(r"Score embarqué \(FPS \+ latence\) : (\d+) / 10", txt)
import csv, os
d = os.path.dirname(m.group(1)) if m else None
lat = list(csv.DictReader(open(os.path.join(d, "latences.csv")))) if d and os.path.exists(os.path.join(d, "latences.csv")) else []
cap = list(csv.DictReader(open(os.path.join(d, "capteurs.csv")))) if d and os.path.exists(os.path.join(d, "capteurs.csv")) else []
json.dump({"etat": "terminé" if rc == 0 and s else "échec", "debut": t0, "code": rc, "texte": txt,
           "score": int(sc.group(1)) if sc else None, "resume": s, "dossier": d,
           "latences": [[float(r["t_s"]), float(r["ms_reseau"]), float(r["ms_bout_en_bout"])] for r in lat],
           "capteurs": [[float(r["t_s"]), float(r["watts_pmic"] or 0), float(r["temp_c"] or 0)] for r in cap if r.get("phase") != "repos"]}, open(R, "w"), ensure_ascii=False)
PY
# la démo reprend toute seule (même commande que lancer_tout.sh)
setsid nohup ~/grn/venv/bin/python live/live_server.py --run final_sam2cp_e120_p20 --port 8080 > resultats/live_server.log 2>&1 < /dev/null &
