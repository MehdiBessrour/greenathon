# -*- coding: utf-8 -*-
"""
21_prune.py — Tour 3 « modèle » : élagage structuré des canaux (Torch-Pruning, DepGraph, Fang et al. CVPR 2023)
du modèle final (final_sam2cp_e120, YOLO11n-seg).
  - critère : magnitude L2 des filtres (MagnitudeImportance p=2), élagage global=False (uniforme par couche)
  - NON élagués : toute la tête Segment (proto des masques + dernières couches de détection) et le bloc d'attention C2PSA
  - sortie : runs_prune/p<ratio>/pruned.pt (module complet, sans reconstruction depuis le yaml), stats.json (params, GFLOPs)
Usage :  python 21_prune.py --ratio 0.2 [--val]  (--val : mAP masques sur la VALIDATION sans réentraînement, CPU)
"""
import argparse
import json
import os
import time

import torch
import sys
import torch_pruning as tp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prune_utils import C2fV2, C3k2V2
from ultralytics import YOLO
from ultralytics.nn.modules import Segment, C2PSA

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--ratio", type=float, required=True)
ap.add_argument("--src", default=os.path.join(WORK, "runs", "final_sam2cp_e120", "weights", "best.pt"))
ap.add_argument("--val", action="store_true")
ap.add_argument("--keep", default="0,1,2,3", help="indices des couches non élaguées (analyse de sensibilité)")
ap.add_argument("--round_to", type=int, default=8)
ap.add_argument("--imp", default="groupnorm", choices=["l2", "groupnorm", "bn"])
a = ap.parse_args()
out = os.path.join(WORK, "runs_prune", "p%02d" % round(a.ratio * 100))
os.makedirs(out, exist_ok=True)

y = YOLO(a.src)
m = y.model.float().cpu()
m.eval()
for p in m.parameters():
    p.requires_grad_(True)
ex = torch.randn(1, 3, 640, 640)


def first(o):
    while isinstance(o, (tuple, list, dict)):
        o = list(o.values())[0] if isinstance(o, dict) else o[0]
    return o


with torch.no_grad():
    ref = first(m(ex))

# Les blocs C2f/C3k2 coupent la sortie de cv1 en deux (chunk) : DepGraph gère mal ce découpage.
# On remplace cv1 par deux convolutions équivalentes (cv0, cv1b), mêmes poids -> sortie identique (recette Torch-Pruning).
import copy
import types
from ultralytics.nn.modules.block import C2f


def _fwd_v2(self, x):
    y = [self.cv0(x), self.cv1b(x)]
    y.extend(mm(y[-1]) for mm in self.m)
    return self.cv2(torch.cat(y, 1))


n_rep = 0
for mod in m.modules():
    if isinstance(mod, C2f) and not hasattr(mod, "cv0"):
        c = mod.c
        a0, a1 = copy.deepcopy(mod.cv1), copy.deepcopy(mod.cv1)
        for dst, sl in ((a0, slice(0, c)), (a1, slice(c, 2 * c))):
            w = mod.cv1.conv.weight.data[sl].clone()
            dst.conv = torch.nn.Conv2d(w.shape[1], c, mod.cv1.conv.kernel_size, mod.cv1.conv.stride, mod.cv1.conv.padding, bias=False)
            dst.conv.weight.data = w
            bn = mod.cv1.bn
            dst.bn = torch.nn.BatchNorm2d(c, eps=bn.eps, momentum=bn.momentum)
            for k in ("weight", "bias", "running_mean", "running_var"):
                getattr(dst.bn, k).data = getattr(bn, k).data[sl].clone()
        mod.cv0, mod.cv1b = a0, a1
        del mod.cv1
        mod.__class__ = C3k2V2 if type(mod).__name__ == "C3k2" else C2fV2
        n_rep += 1
m.eval()
print("blocs C2f/C3k2 convertis :", n_rep)

# couches ignorées : tête Segment complète et attention C2PSA
ignored = [mod for mod in m.modules() if isinstance(mod, (Segment, C2PSA))] + [m.model[int(i)] for i in a.keep.split(",") if i != ""]  # couches sensibles (analyse de sensibilité)
with torch.no_grad():
    print("écart max après conversion (doit être ~0) :", float((first(m(ex)) - ref).abs().max()))
macs0, n0 = tp.utils.count_ops_and_params(m, ex)

IMP = {"l2": lambda: tp.importance.MagnitudeImportance(p=2),
       "groupnorm": lambda: tp.importance.GroupMagnitudeImportance(p=2),   # norme L2 sur tout le groupe couplé (DepGraph)
       "bn": lambda: tp.importance.BNScaleImportance()}[a.imp]()
pruner = tp.pruner.BasePruner(m, ex, importance=IMP,
                                   pruning_ratio=a.ratio, ignored_layers=ignored, round_to=a.round_to)
t = time.time()
pruner.step()
macs1, n1 = tp.utils.count_ops_and_params(m, ex)
with torch.no_grad():
    o = m(ex)
st = {"ratio": a.ratio, "critere": a.imp + " (Torch-Pruning DepGraph)", "round_to": a.round_to, "couches_non_elaguees": a.keep,
      "params_avant": n0, "params_apres": n1, "GFLOPs_avant": round(2 * macs0 / 1e9, 2), "GFLOPs_apres": round(2 * macs1 / 1e9, 2),
      "reduction_params_pct": round(100 * (1 - n1 / n0), 1), "reduction_flops_pct": round(100 * (1 - macs1 / macs0), 1),
      "temps_s": round(time.time() - t, 1)}
print(st)

# sauvegarde : format checkpoint Ultralytics, le module élagué est picklé tel quel (pas de reconstruction yaml)
for p in m.parameters():
    p.requires_grad_(False)
ck = {"model": m.half(), "train_args": {}, "date": time.strftime("%F %T"), "version": "pruned"}
torch.save(ck, os.path.join(out, "pruned.pt"))
if a.val:
    yy = YOLO(os.path.join(out, "pruned.pt"))
    r = yy.val(data=os.path.join(WORK, "data", "balanced", "data.yaml"), split="val", imgsz=640, batch=8, device="cpu",
               plots=False, verbose=False, project=out, name="val_sans_ft", exist_ok=True)
    st["val_mask_mAP50_95_sans_ft"] = float(r.seg.map)
json.dump(st, open(os.path.join(out, "stats.json"), "w"), indent=1)
print(json.dumps(st, ensure_ascii=False))
