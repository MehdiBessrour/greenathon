# -*- coding: utf-8 -*-
"""Classes nécessaires pour recharger un modèle élagué (21_prune.py) : C2f/C3k2 avec cv1 coupé en deux convolutions."""
import torch
from ultralytics.nn.modules.block import C2f, C3k2


def _fwd(self, x):
    y = [self.cv0(x), self.cv1b(x)]
    y.extend(mm(y[-1]) for mm in self.m)
    return self.cv2(torch.cat(y, 1))


class C2fV2(C2f):
    forward = _fwd
    forward_split = _fwd


class C3k2V2(C3k2):
    forward = _fwd
    forward_split = _fwd
