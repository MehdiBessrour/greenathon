# -*- coding: utf-8 -*-
"""make_diagram.py — schéma du workflow de l'agent scientifique -> automation/workflow_diagram.png"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

AUTO = os.path.dirname(os.path.abspath(__file__))
steps = [
    ("Tableau de bord", "bouton Démarrer", "#e8f1ef"), ("Lab API (PC)", "validation, ID", "#e8f1ef"),
    ("n8n Webhook", "orchestrateur", "#fdeede"), ("Santé Pi", "temp, RAM, bridage, verrou", "#fdeede"),
    ("Planificateur", "moteurs x précisions x threads", "#fdeede"), ("Boucle 1 par 1", "annulation, refroidissement", "#fdeede"),
    ("Mesure réelle Pi", "bench_pi.py via SSH, 640x640", "#e3effa"), ("Précision val", "mAP masques, décodage Pi", "#e3effa"),
    ("Analyse", "stats, ablation, Pareto 3 obj.", "#e8f1ef"), ("Rapport + tableau", "export automation/", "#e8f1ef"),
]
fig, ax = plt.subplots(figsize=(13, 4.2))
ax.set_xlim(0, 5 * 2.6)
ax.set_ylim(0, 4.2)
ax.axis("off")
for i, (t, s, col) in enumerate(steps):
    row, c = divmod(i, 5)
    c = c if row == 0 else 4 - c
    x, y = 0.15 + c * 2.6, 2.4 if row == 0 else 0.4
    ax.add_patch(FancyBboxPatch((x, y), 2.2, 1.2, boxstyle="round,pad=0.05", fc=col, ec="#2c5f5a", lw=1.5))
    ax.text(x + 1.1, y + 0.78, t, ha="center", va="center", fontsize=10.5, weight="bold", color="#0b3b38")
    ax.text(x + 1.1, y + 0.38, s, ha="center", va="center", fontsize=8.2, color="#365854")
    if i < len(steps) - 1:
        if i == 4:
            ax.annotate("", xy=(x + 1.1, 1.65), xytext=(x + 1.1, 2.4), arrowprops=dict(arrowstyle="->", color="#2c5f5a"))
        elif row == 0:
            ax.annotate("", xy=(x + 2.6 - 0.05, y + 0.6), xytext=(x + 2.25, y + 0.6), arrowprops=dict(arrowstyle="->", color="#2c5f5a"))
        else:
            ax.annotate("", xy=(x - 0.4 + 0.05, y + 0.6), xytext=(x - 0.05, y + 0.6), arrowprops=dict(arrowstyle="->", color="#2c5f5a"))
ax.text(0.15, 4.0, "Agent scientifique GREENATHON (P6) — vert : PC/tableau de bord · orange : n8n · bleu : Raspberry Pi 5",
        fontsize=10, color="#0b3b38")
fig.tight_layout()
fig.savefig(os.path.join(AUTO, "workflow_diagram.png"), dpi=140)
print("écrit : workflow_diagram.png")
