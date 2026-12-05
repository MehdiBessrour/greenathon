# -*- coding: utf-8 -*-
"""
14_check_pi_postproc.py — Vérifie que les options de vitesse de bench_pi.py (--pipeline, --fastmask)
ne changent pas la précision : AP masques COCO (pycocotools) sur NOTRE test, à partir des prédictions
sauvegardées (--save_preds), + comparaison objet par objet avec le mode séquentiel de référence.
Usage : python work/scripts/14_check_pi_postproc.py ref.pkl autre1.pkl [autre2.pkl ...]
"""
import contextlib
import io
import json
import os
import pickle
import sys

import numpy as np
from pycocotools import mask as mu
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GT = os.path.join(WORK, "data", "coco_test_gt.json")
with contextlib.redirect_stdout(io.StringIO()):
    cg = COCO(GT)
fid = {im["file_name"]: im["id"] for im in cg.dataset["images"]}


def load(p):
    return pickle.load(open(p, "rb"))


def to_coco(preds):
    res = []
    for f, objs in preds.items():
        for c, s, packed in objs:
            m = np.unpackbits(packed)[:640 * 640].reshape(640, 640)
            r = mu.encode(np.asfortranarray(m))
            r["counts"] = r["counts"].decode()
            res.append({"image_id": fid[f], "category_id": c + 1, "segmentation": r, "score": s})
    return res


def ap(preds):
    res = to_coco(preds)
    with contextlib.redirect_stdout(io.StringIO()):
        e = COCOeval(cg, cg.loadRes(res), "segm")
        e.params.imgIds = sorted(fid[f] for f in preds)
        e.evaluate(); e.accumulate(); e.summarize()
    return e.stats[0], e.stats[1], len(res)


ref = load(sys.argv[1])
print("%-40s AP50-95 %.4f | AP50 %.4f | %d masques | %d images" % ((os.path.basename(sys.argv[1]),) + ap(ref) + (len(ref),)))
for p in sys.argv[2:]:
    o = load(p)
    a = ap(o)
    same_n = sum(len(o.get(f, [])) == len(v) for f, v in ref.items())
    ious = []
    for f, v in ref.items():
        for (c1, s1, m1), (c2, s2, m2) in zip(v, o.get(f, [])):
            a1, a2 = np.unpackbits(m1).astype(bool), np.unpackbits(m2).astype(bool)
            u = (a1 | a2).sum()
            ious.append((a1 & a2).sum() / u if u else 1.0)
    print("%-40s AP50-95 %.4f | AP50 %.4f | %d masques | même nb d'objets sur %d/%d images | IoU moyen avec réf. %.4f (min %.3f)"
          % (os.path.basename(p), a[0], a[1], a[2], same_n, len(ref), np.mean(ious) if ious else 1, min(ious) if ious else 1))
