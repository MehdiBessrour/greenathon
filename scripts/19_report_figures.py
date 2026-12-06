# -*- coding: utf-8 -*-
"""
19_report_figures.py — Figures du rapport (PNG 300 dpi + PDF) et historiques des optimisations.
Sorties : work/reports/figures/*.png|pdf, work/reports/figures/README.md, work/reports/history/*.csv|json
Uniquement des valeurs MESURÉES (fichiers record.json, résumés de mesures Pi, journaux des tuners).
Le TEST n'est utilisé que pour des figures de rapport, jamais pour un choix.
Usage :  python work/scripts/19_report_figures.py [--with-val-plots]   (--with-val-plots : matrice de confusion,
         courbes PR et exemples qualitatifs du modèle final, calculés sur CPU)
"""
import argparse
import csv
import glob
import json
import os
import re
import shutil
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(WORK, "reports", "figures")
HIST = os.path.join(WORK, "reports", "history")
os.makedirs(FIG, exist_ok=True)
os.makedirs(HIST, exist_ok=True)
ap = argparse.ArgumentParser()
ap.add_argument("--with-val-plots", action="store_true")
args = ap.parse_args()

# palette sobre (catégorielle validée, ordre fixe)
C = {"bleu": "#2a78d6", "orange": "#eb6834", "vert": "#1baf7a", "jaune": "#eda100", "rose": "#e87ba4", "violet": "#6250d6",
     "gris": "#9a9993", "texte": "#222222"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 100})
README = []


def save(fig, name, titre, explication, source="scripts/19_report_figures.py"):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, "%s.%s" % (name, ext)), dpi=300)
    plt.close(fig)
    README.append((name, titre, explication, source))
    print("figure :", name)


def J(p):
    return json.load(open(p))


def rec(run):
    p = os.path.join(WORK, "runs", run, "record.json")
    return J(p) if os.path.exists(p) else None


def runs_matching(pat):
    out = []
    for f in sorted(glob.glob(os.path.join(WORK, "runs", "*", "record.json"))):
        n = os.path.basename(os.path.dirname(f))
        if re.match(pat, n):
            r = J(f)
            if "eval" in r:
                out.append((n, r))
    return out


# ============================ 1) Historiques des tuners Pi ================================================
def dump_csv(path, rows):
    if not rows:
        return
    keys = sorted({k for r in rows for k in r})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


r1 = J(os.path.join(WORK, "runs_pi_tuner", "pi_tuner_summary.json"))
rows1 = []
for r in r1["records"]:
    base = {"tour": 1, "essai": r["trial"], "etat": r["etat"], **{"param_" + k: v for k, v in r["params"].items()},
            "identique_ref": r.get("identique"), "iou_ref": r.get("iou_moyen_vs_ref"), "t_wall_s": r.get("t_wall_s")}
    for g in r.get("rungs", []):
        rows1.append(dict(base, fidelite_images=g["images"], p95_ms=g["p95"], p50_ms=g["p50"], fps=g["fps"],
                          throttled=" ".join(g["throttled"])))
    if r["etat"] == "terminé":
        rows1.append(dict(base, fidelite_images="final", p95_ms=r["p95"], p50_ms=r.get("p50"), fps=r.get("fps"),
                          j_img=r.get("j_img"), w_net=r.get("w_net"), temp_max=r.get("temp"), ram_mo=r.get("ram")))
for t, v in r1.get("race", {}).items():
    for i, s in enumerate(v):
        rows1.append({"tour": 1, "essai": int(t), "etat": "course finale", "passage": i, "p95_ms": s["p95"], "fps": s["fps"], "j_img": s["j_img"]})
dump_csv(os.path.join(HIST, "pi_tuner_tour1_historique.csv"), rows1)
shutil.copy(os.path.join(WORK, "runs_pi_tuner", "pi_tuner_summary.json"), os.path.join(HIST, "pi_tuner_tour1_historique.json"))
shutil.copy(os.path.join(WORK, "runs_pi_tuner", "pi_tuner.log"), os.path.join(HIST, "pi_tuner_tour1.log"))

r2 = J(os.path.join(WORK, "runs_pi_tuner_r2", "pi_tuner_r2_summary.json"))
rows2 = [{"tour": 2, "essai": r["trial"], "etat": r["etat"], **{"param_" + k: v for k, v in r["params"].items()},
          "p95_ms": r.get("p95"), "fps": r.get("fps"), "j_img": r.get("j_img"), "w_net": r.get("w_net"), "temp_max": r.get("temp"),
          "iou_ref": r.get("iou_ref"), "t_wall_s": r.get("t_wall_s")} for r in r2["records"]]
for n, m in r2.get("race", {}).items():
    rows2.append({"tour": 2, "essai": n, "etat": "course finale (médiane)", "p95_ms": m["p95"], "fps": m["fps"], "j_img": m["j"],
                  "w_net": m["w"], "temp_max": m["temp"]})
dump_csv(os.path.join(HIST, "pi_tuner_tour2_historique.csv"), rows2)
shutil.copy(os.path.join(WORK, "runs_pi_tuner_r2", "pi_tuner_r2_summary.json"), os.path.join(HIST, "pi_tuner_tour2_historique.json"))
shutil.copy(os.path.join(WORK, "runs_pi_tuner_r2", "pi_tuner_r2.log"), os.path.join(HIST, "pi_tuner_tour2.log"))
for f in ("runs/tune_summary.json",):
    if os.path.exists(os.path.join(WORK, f)):
        shutil.copy(os.path.join(WORK, f), os.path.join(HIST, "minituning_optuna_entrainement.json"))
with open(os.path.join(HIST, "NOTE.md"), "w") as f:
    f.write("Les études Optuna ont été exécutées en mémoire (pas de fichier .db) : l'historique COMPLET de chaque essai\n"
            "(paramètres, fidélité, mesures, état) est sauvegardé ici en CSV et JSON, ainsi que les journaux bruts.\n"
            "Important : les mesures Pi du tour 1 (et les mesures Pi entre 20h47 et 01h40 le 5-6/12) ont été ralenties par un\n"
            "processus de test resté actif sur la Pi ; le tour 2 et les mesures finales ont été faits après redémarrage.\n")

# ============================ 2) Figures des tuners ===========================================================
# Tour 1 : convergence p95 + élagués
fig, ax = plt.subplots(figsize=(8, 4.2))
best, xs, ys = 1e9, [], []
for r in sorted(r1["records"], key=lambda r: r["trial"]):
    if r["etat"] == "terminé":
        ax.scatter(r["trial"], r["p95"], c=C["bleu"], s=30, zorder=3)
        best = min(best, r["p95"])
    elif r.get("rungs"):
        g = r["rungs"][-1]
        ax.scatter(r["trial"], g["p95"], marker="x", c=C["gris"], s=25, zorder=2)
    xs.append(r["trial"]); ys.append(best if best < 1e9 else np.nan)
ax.step(xs, ys, where="post", c=C["orange"], lw=2, label="meilleur p95 (essais terminés)")
ax.axhline(150, ls="--", c=C["texte"], lw=1)
ax.text(0.5, 152, "seuil jury 150 ms", fontsize=8)
ax.scatter([], [], c=C["bleu"], label="essai terminé (150 images)")
ax.scatter([], [], marker="x", c=C["gris"], label="essai arrêté tôt (Hyperband)")
ax.set_ylim(0, 400)
ax.set_xlabel("Essai n°")
ax.set_ylabel("Latence p95 bout en bout (ms)")
ax.set_title("Tuner Pi tour 1 (TPE + Hyperband) : convergence de la latence p95")
ax.legend(fontsize=8, loc="upper right")
save(fig, "tuner1_convergence", "Tour 1 : convergence de la latence p95",
     "p95 de chaque essai (croix = arrêté tôt par Hyperband, valeur au dernier palier atteint) et meilleur p95 cumulé. "
     "Mesures faites pendant la période où la Pi était ralentie (voir history/NOTE.md).")

# Tour 1 : budget Hyperband
fig, ax = plt.subplots(figsize=(8, 3.2))
for r in r1["records"]:
    n = max([g["images"] for g in r.get("rungs", [])] or [0])
    ax.bar(r["trial"], n, color=C["bleu"] if r["etat"] == "terminé" else C["gris"])
ax.set_xlabel("Essai n°")
ax.set_ylabel("Images chronométrées")
ax.set_yticks([20, 60, 150])
ax.set_title("Tour 1 : budget alloué par Hyperband (20 → 60 → 150 images)")
save(fig, "tuner1_budget_hyperband", "Tour 1 : budget Hyperband par essai",
     "Nombre d'images chronométrées pour chaque essai : la plupart des réglages sont arrêtés après 20 images.")

# Tour 2 : Pareto + hypervolume
fig, ax = plt.subplots(figsize=(7.5, 4.8))
for w in r2.get("warm_points", []):
    if w["j_img"] < 1.5:
        ax.scatter(w["fps"], w["j_img"], marker="D", c=C["gris"], s=25, alpha=0.7)
fin = [r for r in r2["records"] if r["etat"] == "terminé"]
feas = [r for r in fin if r["fps"] >= 10.3 and r["p95"] <= 145]
for r in fin:
    ok = r in feas
    ax.scatter(r["fps"], r["j_img"], c=C["vert"] if ok else C["orange"], s=40, edgecolors="white", zorder=3)
front = sorted([r for r in feas if not any(o["j_img"] <= r["j_img"] and o["fps"] >= r["fps"] and (o["j_img"] < r["j_img"] or o["fps"] > r["fps"])
                                            for o in feas)], key=lambda r: r["fps"])
if front:
    ax.plot([r["fps"] for r in front], [r["j_img"] for r in front], c=C["vert"], lw=1.5)
ax.axvline(10.3, ls="--", c=C["texte"], lw=1)
ax.text(10.32, ax.get_ylim()[1] * 0.97 if ax.get_ylim()[1] else 1, "FPS ≥ 10,3", fontsize=8, va="top")
ax.scatter([], [], c=C["vert"], label="tour 2, faisable"); ax.scatter([], [], c=C["orange"], label="tour 2, hors contraintes")
ax.scatter([], [], marker="D", c=C["gris"], label="tour 1 (démarrage à chaud)")
ax.set_xlabel("FPS (bout en bout)")
ax.set_ylabel("Énergie nette (J / image)")
ax.set_title("Tuner Pi tour 2 (MOTPE) : front de Pareto énergie – vitesse")
ax.legend(fontsize=8)
save(fig, "tuner2_pareto", "Tour 2 : front de Pareto J/image vs FPS",
     "Essais du tour 2 (vert = respecte FPS ≥ 10,3 et p95 ≤ 145 ms), front de Pareto, points du tour 1 réinjectés (gris).")
hv = [h for h in r2.get("hypervolume", []) if h["source"] != "tour1"]
if hv:
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.plot([h["trial"] for h in hv], [h["hv"] for h in hv], c=C["bleu"], lw=2)
    ax.set_xlabel("Essai n°")
    ax.set_ylabel("Hypervolume (faisable)")
    ax.set_title("Tour 2 : hypervolume du front faisable (réf. FPS 0, 1,5 J)")
    save(fig, "tuner2_hypervolume", "Tour 2 : hypervolume vs essai", "Progression de l'hypervolume du front faisable.")

# Importance des paramètres (PED-ANOVA, Optuna) pour les deux tours
try:
    import optuna
    from optuna.distributions import CategoricalDistribution, IntDistribution
    from optuna.importance import PedAnovaImportanceEvaluator, get_param_importances
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def importance(records, val_key, direction):
        st = optuna.create_study(direction=direction)
        keys = sorted({k for r in records for k in r["params"]})
        dist = {}
        for k in keys:
            vals = sorted({r["params"].get(k) for r in records}, key=str)
            dist[k] = CategoricalDistribution(vals)
        for r in records:
            p = {k: r["params"].get(k) for k in keys}
            st.add_trial(optuna.trial.create_trial(params=p, distributions=dist, value=r[val_key]))
        return get_param_importances(st, evaluator=PedAnovaImportanceEvaluator())

    sets = []
    # tour 1 : tous les essais ayant au moins le 1er palier (p95 au plus haut palier atteint)
    rr = [dict(params=r["params"], v=r["rungs"][-1]["p95"]) for r in r1["records"] if r.get("rungs")]
    sets.append(("Tour 1 (p95, à minimiser)", importance(rr, "v", "minimize")))
    rr = [dict(params=r["params"], v=r["j_img"]) for r in r2["records"] if r["etat"] == "terminé" and r.get("j_img")]
    if len(rr) >= 5:
        sets.append(("Tour 2 (J/image, à minimiser)", importance(rr, "v", "minimize")))
    fig, axs = plt.subplots(1, len(sets), figsize=(5.2 * len(sets), 3.8))
    axs = np.atleast_1d(axs)
    for ax, (t, imp) in zip(axs, sets):
        items = sorted(imp.items(), key=lambda x: x[1])[-8:]
        ax.barh([k for k, _ in items], [v for _, v in items], color=C["bleu"])
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("Importance (PED-ANOVA)")
    fig.suptitle("Importance des paramètres d'exécution sur la Pi", fontsize=11)
    save(fig, "tuners_importance_parametres", "Importance des paramètres (tours 1 et 2)",
         "PED-ANOVA (Watanabe et al., IJCAI 2023, implémenté dans Optuna ; fANOVA demanderait scikit-learn, non installé).")
except Exception as e:
    print("importance non calculée :", e)

# ============================ 3) Figures du rapport =============================================================
# Répartition des classes
rows = list(csv.DictReader(open(os.path.join(WORK, "reports", "p1_class_balance.csv"))))
rows = [r for r in rows if not r["classe"].startswith("IMAGES")]
x = np.arange(len(rows))
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(x - 0.2, [int(r["train_avant"]) for r in rows], 0.4, color=C["gris"], label="train avant équilibrage")
ax.bar(x + 0.2, [int(r["train_apres"]) for r in rows], 0.4, color=C["bleu"], label="train après équilibrage")
ax.set_xticks(x); ax.set_xticklabels([r["classe"] for r in rows])
ax.set_ylabel("Instances (masques)")
ax.set_title("Répartition des classes du train avant / après équilibrage")
ax.legend(fontsize=8)
save(fig, "p1_repartition_classes", "Répartition des classes avant/après équilibrage",
     "Instances par classe dans le train (val et test inchangés).", "scripts/03_balance.py + 19_report_figures.py")

# Courbes d'entraînement
groups = [("baseline_s0", C["bleu"], "-"), ("baseline_s1", C["bleu"], ":"), ("baseline_s2", C["bleu"], "--"),
          ("sam2_s0", C["orange"], "-"), ("sam2_strict_s0", C["violet"], "-"), ("sam2cp_s0", C["rose"], "-"),
          ("yolo26n_s0", C["vert"], "-"), ("final_sam2cp_e120", C["texte"], "-")]
fig, ax = plt.subplots(figsize=(8.5, 4.5))
for n, col, ls in groups:
    r = rec(n)
    if r:
        e = [p["epoch"] for p in r["epochs"]]
        v = [p.get("metrics/mAP50-95(M)") for p in r["epochs"]]
        ax.plot(e, v, c=col, ls=ls, lw=1.6 if n.startswith("final") else 1.1, label=n)
ax.set_xlabel("Epoch")
ax.set_ylabel("mAP50-95 masques (validation)")
ax.set_title("Courbes d'entraînement (validation, masques)")
ax.legend(fontsize=7, ncol=2)
save(fig, "entrainement_courbes", "Courbes d'entraînement", "mAP50-95 des masques sur la validation à chaque epoch, pour chaque run.")

# Ablation P3 (barres d'erreur des graines)
ab = [("Baseline", r"^baseline_s\d+$", C["bleu"]), ("SAM 2\nIoU ≥ 0,5", r"^sam2_s\d+$", C["orange"]),
      ("SAM 2 strict\nIoU ≥ 0,85", r"^sam2_strict_s\d+$", C["violet"]), ("SAM 2\ncopier-coller", r"^sam2cp_s\d+$", C["rose"]),
      ("YOLO26n", r"^yolo26n_s\d+$", C["vert"]), ("Final 120 ep.\n(cp + tuning)", r"^final_", C["texte"])]
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, sp in zip(axs, ("val", "test")):
    for i, (lab, pat, col) in enumerate(ab):
        v = [r["eval"][sp]["mask_mAP50_95"] for _, r in runs_matching(pat)]
        if not v:
            continue
        m = statistics.mean(v)
        sd = statistics.stdev(v) if len(v) > 1 else 0
        ax.bar(i, m, color=col, yerr=sd if len(v) > 1 else None, capsize=4)
        ax.text(i, m + (sd or 0) + 0.004, "%.3f\nn=%d" % (m, len(v)), ha="center", fontsize=7)
    ax.set_xticks(range(len(ab)))
    ax.set_xticklabels([a[0] for a in ab], fontsize=7)
    ax.set_title("VALIDATION (choix)" if sp == "val" else "TEST (rapport seulement)")
    ax.set_ylim(0.38, 0.58)
axs[0].set_ylabel("mAP50-95 masques (moyenne ± écart-type des graines)")
fig.suptitle("Ablation P3 : apport des méthodes « foundation model » (SAM 2)", fontsize=11)
save(fig, "p3_ablation", "Ablation P3 (moyenne ± écart-type des graines)",
     "mAP50-95 masques par méthode ; n = nombre de graines. Choix sur la validation, test pour le rapport.")

# AP par classe baseline vs final
b = [r for _, r in runs_matching(r"^baseline_s\d+$")]
fr = rec("final_sam2cp_e120")
if b and fr:
    names = list(fr["eval"]["val"]["per_class"].keys())
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, sp in zip(axs, ("val", "test")):
        bm = [statistics.mean(r["eval"][sp]["per_class"][c]["mask_mAP50_95"] for r in b) for c in names]
        fm = [fr["eval"][sp]["per_class"][c]["mask_mAP50_95"] for c in names]
        xx = np.arange(len(names))
        ax.bar(xx - 0.2, bm, 0.4, color=C["gris"], label="baseline (moy. 3 graines)")
        ax.bar(xx + 0.2, fm, 0.4, color=C["bleu"], label="modèle final")
        ax.set_xticks(xx); ax.set_xticklabels(names, rotation=30, fontsize=8)
        ax.set_title("VALIDATION" if sp == "val" else "TEST (rapport)")
    axs[0].set_ylabel("mAP50-95 masques")
    axs[0].legend(fontsize=8)
    fig.suptitle("AP masques par classe : baseline vs modèle final", fontsize=11)
    save(fig, "ap_par_classe", "AP par classe baseline vs final", "mAP50-95 masques par classe.")

# Pareto officiel précision – latence – énergie (mesures Pi propres)
quant = {r["modele"]: float(r["mask_mAP50_95"]) for r in csv.DictReader(open(os.path.join(WORK, "reports", "p5_quant.csv")))}
pts = []
for f in sorted(glob.glob(os.path.join(WORK, "reports", "p5_pi", "jury_*", "summary.json"))):
    s = J(f)
    n = os.path.basename(os.path.dirname(f))
    if n in ("jury_022306", "jury_025549"):
        model = "YOLO26n NCNN FP16" if n == "jury_022306" else "Final (YOLO11n cp) NCNN FP16"
        acc = (rec("yolo26n_s0") if n == "jury_022306" else fr)["eval"]["test"]["mask_mAP50_95"]
        pts.append((model, s["latence_bout_en_bout_ms"]["p95"], acc, s["energie_J_par_image_nette"], s["fps_bout_en_bout"], "jury (300 test)"))
pj = os.path.join(WORK, "reports", "p5_pi", "jury_063741_p20_officiel", "summary.json")
if os.path.exists(pj):   # modèle embarqué officiel : final élagué p20 (précision test PyTorch, rapport)
    s = J(pj)
    pts.append(("Final élagué p20 NCNN FP16 (officiel)", s["latence_bout_en_bout_ms"]["p95"],
                J(os.path.join(WORK, "runs_prune", "p20", "precision_pt_val_test.json"))["p20_ft60_test"],
                s["energie_J_par_image_nette"], s["fps_bout_en_bout"], "jury (300 test)"))
la = os.path.join(WORK, "automation", "experiment_results.json")
if os.path.exists(la):
    for r in J(la)["configurations"]:
        if r["config"].startswith("final"):
            continue
        tr = {"yolo11n": "baseline_s0", "yolo26n": "yolo26n_s0"}[r["config"].split("_")[0]]
        acc_map = {"yolo11n_ncnn_fp16": quant.get("ncnn_fp16"), "yolo11n_ncnn_fp32": quant.get("ncnn_fp32"),
                   "yolo11n_onnx_fp32": quant.get("onnx_fp32"), "yolo11n_onnx_int8": quant.get("onnx_int8"),
                   "yolo26n_ncnn_fp16": rec("yolo26n_s0")["eval"]["test"]["mask_mAP50_95"]}
        acc = acc_map.get(r["config"])
        if acc is None:
            continue
        pts.append((r["config"].replace("_", " ").upper(), r["p95_ms_mediane"], acc, r["j_par_image"], r["fps_mediane"], "agent n8n (30 val)"))
if pts:
    fig, ax = plt.subplots(figsize=(8.5, 5))
    sc = ax.scatter([p[1] for p in pts], [p[2] for p in pts], c=[p[3] for p in pts], cmap="viridis_r", s=90, edgecolors="k", linewidths=0.4)
    OFF = {"Final élagué": (25, -10), "Final": (12, -28), "YOLO26n NCNN FP16": (-10, 40), "YOLO11N NCNN FP16": (45, 55), "YOLO26N NCNN FP16": (45, -38),
           "YOLO11N ONNX INT8": (15, -35), "YOLO11N ONNX FP32": (-40, 60), "YOLO11N NCNN FP32": (-30, 100)}
    for p in pts:
        off = next((v for k, v in OFF.items() if p[0].startswith(k)), (6, 6))
        ax.annotate("%s\n%s · %.1f FPS · %.2f J" % (p[0], p[5], p[4], p[3]), (p[1], p[2]), fontsize=6.3, xytext=off,
                    textcoords="offset points", arrowprops=dict(arrowstyle="-", color=C["gris"], lw=0.5))
    ax.set_xlim(85, 320); ax.set_ylim(0.468, 0.53)
    front = [p for p in pts if not any(o[1] <= p[1] and o[2] >= p[2] and o[3] <= p[3] and (o[1] < p[1] or o[2] > p[2] or o[3] < p[3]) for o in pts)]
    ax.scatter([p[1] for p in front], [p[2] for p in front], s=220, facecolors="none", edgecolors=C["orange"], linewidths=1.5, label="non dominé (3 objectifs)")
    ax.axvline(150, ls="--", c=C["texte"], lw=1)
    plt.colorbar(sc, ax=ax, label="Énergie nette (J / image)")
    ax.set_xlabel("Latence p95 bout en bout sur Raspberry Pi 5 (ms)")
    ax.set_ylabel("mAP50-95 masques (test, rapport)")
    ax.set_title("Pareto précision – latence – énergie (mesures réelles sur la Pi)")
    ax.legend(fontsize=8, loc="upper right")
    save(fig, "pareto_officiel_precision_latence_energie", "Pareto officiel précision–latence–énergie",
         "Mesures réelles sur la Pi (après redémarrage) ; précision = mAP masques TEST du modèle/format (export mesuré "
         "sur PC pour les variantes de format) ; cercle orange = non dominé sur les 3 objectifs.")

# Progression Pi
steps = [("1. Départ\nmasques\nimage entière", "ncnn_fp16_t4_n300", True), ("2. Masques\nrapides\n(dans la boîte)", "v_seq_fast_t4", False),
         ("3. Tuner\ntour 1", "jury_002706", False), ("4. Pi\nredémarrée\nYOLO26n", "jury_022306", True),
         ("5. Modèle\nfinal\nYOLO11n cp", "jury_025549", True)]
vals = []
for lab, d, clean in steps:
    f = os.path.join(WORK, "reports", "p5_pi", d, "summary.json")
    if os.path.exists(f):
        s = J(f)
        vals.append((lab, s["fps_bout_en_bout"], s["latence_bout_en_bout_ms"]["p95"], s["energie_J_par_image_nette"], clean))
if vals:
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, k, t in zip(axs, (1, 2, 3), ("FPS (≥ 10 → 6 pts)", "p95 (ms, < 150 → 4 pts)", "J / image")):
        ax.bar(range(len(vals)), [v[k] for v in vals], color=[C["bleu"] if v[4] else C["gris"] for v in vals])
        for i, v in enumerate(vals):
            ax.text(i, v[k], "%.2f" % v[k] if k == 3 else "%.1f" % v[k] if k == 1 else "%.0f" % v[k], ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(vals))); ax.set_xticklabels([v[0] for v in vals], fontsize=6.5)
        ax.set_title(t, fontsize=9)
    axs[0].axhline(10, ls="--", c=C["texte"], lw=1)
    axs[1].axhline(150, ls="--", c=C["texte"], lw=1)
    fig.suptitle("Progression des mesures sur la Raspberry Pi 5 (640x640, bout en bout) — gris : Pi ralentie par un processus de test",
                 fontsize=10)
    save(fig, "pi_progression", "Progression Pi (FPS, p95, J/image)",
         "Étapes successives ; barres grises = mesures faites pendant que la Pi était ralentie (processus de test resté actif).")

# Copies : exemples SAM 2, workflow n8n, Pareto de l'agent, équilibrage
for src, name, t, e in [("reports/p3_sam2cp_examples.jpg", "p3_exemples_sam2_copier_coller", "Exemples SAM 2 copier-coller",
                         "Vert : masques humains ; rouge : objets collés (découpes SAM 2, IoU ≥ 0,85)."),
                        ("reports/p3_sam2_grid_2_most_changed.jpg", "p3_sam2_raffinement_exemples", "SAM 2 raffinement (masques les plus changés)",
                         "Gauche : masque humain ; droite : masque SAM 2."),
                        ("automation/workflow_diagram.png", "p6_workflow_n8n", "Schéma du workflow de l'agent n8n", "Agent scientifique (P6)."),
                        ("automation/pareto.png", "p6_pareto_agent", "Pareto calculé par l'agent n8n", "Campagne automatique de 02h57."),
                        ("reports/p1_mask_check_2_augment.jpg", "p1_verification_masques_augmentation", "Vérification visuelle des masques",
                         "Paires source / copie augmentée (flip/rotation).")]:
    p = os.path.join(WORK, src)
    if os.path.exists(p):
        shutil.copy(p, os.path.join(FIG, name + os.path.splitext(p)[1]))
        README.append((name, t, e, "copie de " + src))

# Matrice de confusion, courbes PR et exemples qualitatifs du modèle final (validation / test), sur CPU
if args.with_val_plots and fr:
    from ultralytics import YOLO
    import cv2
    w = os.path.join(WORK, "runs", "final_sam2cp_e120", "weights", "best.pt")
    m = YOLO(w)
    out = m.val(data=os.path.join(WORK, "data", "balanced", "data.yaml"), split="val", imgsz=640, batch=4, device="cpu",
                plots=True, project=os.path.join(WORK, "reports", "figures_tmp"), name="val_final", exist_ok=True, verbose=False)
    d = os.path.join(WORK, "reports", "figures_tmp", "val_final")
    for f, n, t in [("confusion_matrix_normalized.png", "final_matrice_confusion", "Matrice de confusion normalisée (validation)"),
                    ("MaskPR_curve.png", "final_courbe_PR_masques", "Courbes précision–rappel des masques (validation)"),
                    ("MaskF1_curve.png", "final_courbe_F1_masques", "Courbe F1 des masques (validation)")]:
        if os.path.exists(os.path.join(d, f)):
            shutil.copy(os.path.join(d, f), os.path.join(FIG, n + ".png"))
            README.append((n, t, "Ultralytics val, modèle final, validation.", "scripts/19_report_figures.py --with-val-plots"))
    # exemples qualitatifs (test, rapport)
    import random
    T = os.path.join(WORK, "data", "balanced", "test", "images")
    ims = sorted(random.Random(7).sample(sorted(os.listdir(T)), 8))
    tiles = []
    for f in ims:
        r = m.predict(os.path.join(T, f), conf=0.25, device="cpu", verbose=False, retina_masks=True)[0]
        tiles.append(cv2.resize(r.plot(boxes=True, labels=True, line_width=2, font_size=12), (400, 400)))
    grid = np.vstack([np.hstack(tiles[i * 4:(i + 1) * 4]) for i in range(2)])
    cv2.imwrite(os.path.join(FIG, "final_exemples_predictions.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
    README.append(("final_exemples_predictions", "Exemples qualitatifs du modèle final (test)",
                   "8 images de test tirées au hasard (graine 7), conf 0,25.", "scripts/19_report_figures.py --with-val-plots"))

# Tour 3 « modèle » : élagage structuré — FLOPs, latence réseau sur la Pi, énergie, précision (val) par ratio
try:
    vit = J(os.path.join(WORK, "runs_prune", "pi_vitesse_r8_sans_ft", "summary.json"))["resultats"]
    course = os.path.join(WORK, "runs_prune", "pi_course2", "summary.json")
    course = J(course)["resultats"] if os.path.exists(course) else {}
    rows = [("Final (0 %)", 10.36, vit["model_final"], fr["eval"]["val"]["mask_mAP50_95"], course.get("model_final"))]
    for r in (20, 30, 40):
        st = J(os.path.join(WORK, "runs_prune", "p%d" % r, "stats.json"))
        rcs = glob.glob(os.path.join(WORK, "runs_prune", "p%d" % r, "record_*.json"))
        acc = max(J(f)["val_mask_mAP50_95"] for f in rcs) if rcs else None   # meilleur réentraînement (validation)
        rows.append(("Élagué %d %%" % r, st["GFLOPs_apres"], vit.get("model_p%dr8_noft" % r), acc, course.get("model_p%d" % r)))
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    lab = [r[0] for r in rows]
    axs[0].bar(lab, [r[1] for r in rows], color=C["bleu"]); axs[0].set_ylabel("GFLOPs (640x640)")
    axs[1].bar(lab, [r[2]["reseau_p50"] for r in rows], color=C["bleu"]); axs[1].set_ylabel("Latence réseau p50 sur la Pi (ms)")
    axs[2].bar(lab, [r[2]["j_img"] for r in rows], color=C["bleu"]); axs[2].set_ylabel("Énergie nette (J / image)")
    for ax, k in zip(axs, (1, "reseau_p50", "j_img")):
        for i, r in enumerate(rows):
            v = r[1] if k == 1 else r[2][k]
            ax.text(i, v, ("%.2f" if k != "reseau_p50" else "%.1f") % v, ha="center", va="bottom", fontsize=7)
        ax.tick_params(axis="x", labelsize=7)
    fig.suptitle("Tour 3 : élagage structuré des canaux (Torch-Pruning, multiples de 8) — mesures Pi avant réentraînement", fontsize=10)
    save(fig, "tour3_elagage_cout", "Tour 3 : coût des modèles élagués",
         "GFLOPs, latence réseau p50 et J/image mesurés sur la Pi (150 images val x 2 passages, médiane) ; poids non réentraînés "
         "(la vitesse du réseau ne dépend pas des valeurs des poids).")
    pts = [(r[0], r[2]["j_img"] if not r[4] else r[4]["j_img"], r[3], r[1]) for r in rows if r[3] is not None]
    if len(pts) > 1:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sc = ax.scatter([p[1] for p in pts], [p[2] for p in pts], c=[p[3] for p in pts], cmap="viridis_r", s=90, edgecolors="k")
        for p in pts:
            ax.annotate(p[0] + " (PyTorch)", (p[1], p[2]), fontsize=8, xytext=(-40, 8), textcoords="offset points")
        nv = os.path.join(WORK, "runs_prune", "p20", "precision_ncnn_val.json")
        if os.path.exists(nv):   # précision du format déployé (NCNN FP16), même protocole pour les deux modèles
            q = J(nv)
            ej = {r[0]: (r[4] or r[2])["j_img"] for r in rows}
            ax.scatter([ej["Final (0 %)"], ej["Élagué 20 %"]], [q["final"], q["p20"]], marker="s", facecolors="none",
                       edgecolors=C["orange"], s=70, label="format NCNN FP16 déployé")
            ax.legend(fontsize=8, loc="lower right")
        ax.margins(x=0.25, y=0.15)
        ax.axhline(0.540, ls="--", c=C["texte"], lw=1); ax.text(ax.get_xlim()[0], 0.5405, " seuil 0,540 (final − 0,005)", fontsize=7)
        plt.colorbar(sc, ax=ax, label="GFLOPs")
        ax.set_xlabel("Énergie nette sur la Pi (J / image)")
        ax.set_ylabel("mAP50-95 masques (VALIDATION)")
        ax.set_title("Tour 3 : Pareto précision – énergie – FLOPs")
        save(fig, "tour3_pareto_precision_energie_flops", "Tour 3 : Pareto précision–énergie–FLOPs",
             "Modèle final vs élagué 20 % réentraîné (60 epochs) ; ronds = PyTorch, carrés = format NCNN FP16 déployé (validation).")
except Exception as e:
    print("figures tour 3 non produites :", e)

with open(os.path.join(FIG, "README.md"), "w") as f:
    f.write("# Figures du rapport (PNG 300 dpi + PDF)\n\nGénérées par `scripts/19_report_figures.py` à partir des mesures réelles.\n\n")
    f.write("| Fichier | Titre | Ce qu'elle montre | Source |\n|---|---|---|---|\n")
    for n, t, e, s in README:
        f.write("| `%s` | %s | %s | %s |\n" % (n, t, e.replace("|", "/"), s))
print("README :", os.path.join(FIG, "README.md"))
