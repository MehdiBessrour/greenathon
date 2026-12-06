# -*- coding: utf-8 -*-
"""
24_sim_trajectory.py — Simulation drone : trajectoire x/y de la caméra et panorama de fond, estimés UNE fois depuis la vidéo.
  - mouvement image par image par corrélation de phase (cv2.phaseCorrelate, fenêtre de Hanning) entre images successives
    (le mouvement du contenu de l'image est l'opposé du mouvement de la caméra)
  - trajectoire cumulée en pixels, vitesse (px/s et m/s à l'échelle du scénario 2 cm/px), synchronisée sur l'horodatage vidéo
  - panorama : chaque image est posée à sa position estimée (fond de la vue 3D)
Usage : python 24_sim_trajectory.py plage.mp4 [--out dossier]   ->  plage_trajectory.json + plage_panorama.jpg
"""
import argparse
import json
import os

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--out", default=None)
ap.add_argument("--scale", type=float, default=0.02, help="mètres par pixel (échelle du scénario de simulation)")
ap.add_argument("--pano_scale", type=float, default=0.5, help="réduction des images dans le panorama")
a = ap.parse_args()
out = a.out or os.path.dirname(os.path.abspath(a.video))
base = os.path.splitext(os.path.basename(a.video))[0]

cap = cv2.VideoCapture(a.video)
fps = cap.get(cv2.CAP_PROP_FPS) or 9.0
frames = []
while True:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(cv2.resize(f, (640, 640)) if f.shape[:2] != (640, 640) else f)
n = len(frames)
W = 320                                     # corrélation de phase sur des images réduites (rapide, robuste au bruit)
win = cv2.createHanningWindow((W, W), cv2.CV_32F)
gray = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (W, W)).astype(np.float32) for f in frames]
x = y = 0.0
traj = [{"i": 0, "t": 0.0, "x": 0.0, "y": 0.0, "dx": 0.0, "dy": 0.0, "confiance": 1.0, "suivi": "départ"}]
for i in range(1, n):
    (dx, dy), resp = cv2.phaseCorrelate(gray[i - 1], gray[i], win)
    dx, dy = dx * 640 / W, dy * 640 / W     # en pixels de l'image 640x640
    ok = resp > 0.05 and max(abs(dx), abs(dy)) < 200
    if not ok:                              # mouvement incertain : on garde la vitesse précédente (inertie)
        dx, dy = traj[-1]["dx"], traj[-1]["dy"]
    x -= dx                                 # la caméra bouge à l'opposé du contenu de l'image
    y -= dy
    traj.append({"i": i, "t": round(i / fps, 4), "x": round(x, 2), "y": round(y, 2), "dx": round(-dx, 3), "dy": round(-dy, 3),
                 "confiance": round(float(resp), 3), "suivi": "suivi" if ok else "incertain (inertie)"})
# vitesse lissée (moyenne glissante sur 5 images)
vx = np.convolve([p["dx"] for p in traj], np.ones(5) / 5, mode="same") * fps
vy = np.convolve([p["dy"] for p in traj], np.ones(5) / 5, mode="same") * fps
for p, a_, b_ in zip(traj, vx, vy):
    p["vitesse_px_s"] = round(float(np.hypot(a_, b_)), 2)
    p["vitesse_m_s"] = round(float(np.hypot(a_, b_)) * a.scale, 3)
    p["cap_deg"] = round(float(np.degrees(np.arctan2(a_, -b_))), 1)   # 0° = vers le haut de l'image

# panorama : chaque image placée à sa position (centre de l'image = position caméra)
s = a.pano_scale
xs, ys = [p["x"] for p in traj], [p["y"] for p in traj]
x0, y0 = min(xs) - 320, min(ys) - 320
Wp, Hp = int((max(xs) + 320 - x0) * s) + 2, int((max(ys) + 320 - y0) * s) + 2
acc = np.zeros((Hp, Wp, 3), np.float32)
cnt = np.zeros((Hp, Wp, 1), np.float32)
tile = int(640 * s)
for f, p in zip(frames, traj):
    u, v = int((p["x"] - 320 - x0) * s), int((p["y"] - 320 - y0) * s)
    acc[v:v + tile, u:u + tile] += cv2.resize(f, (tile, tile)).astype(np.float32)
    cnt[v:v + tile, u:u + tile] += 1
pano = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.array([128, 140, 150], np.float32))
cv2.imwrite(os.path.join(out, base + "_panorama.jpg"), pano.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 85])
mean_bgr = [float(v) for v in np.mean([f.mean(axis=(0, 1)) for f in frames], axis=0)]
res = {"video": os.path.basename(a.video), "fps": fps, "images": n, "duree_s": round(n / fps, 2), "taille": 640,
       "echelle_m_par_px": a.scale, "methode": "cv2.phaseCorrelate (Hanning, 320x320) entre images successives, cumul",
       "panorama": {"fichier": base + "_panorama.jpg", "x_min_px": x0, "y_min_px": y0, "largeur_px": Wp / s, "hauteur_px": Hp / s},
       "couleur_moyenne_rgb": [round(mean_bgr[2]), round(mean_bgr[1]), round(mean_bgr[0])],
       "distance_m": round(sum(np.hypot(p["dx"], p["dy"]) for p in traj) * a.scale, 2),
       "vitesse_moy_m_s": round(float(np.mean([p["vitesse_m_s"] for p in traj])), 3),
       "trajectoire": traj}
json.dump(res, open(os.path.join(out, base + "_trajectory.json"), "w"), ensure_ascii=False)
print({k: v for k, v in res.items() if k != "trajectoire"})
print("suivi incertain :", sum(p["suivi"] != "suivi" for p in traj[1:]), "/", n - 1)
