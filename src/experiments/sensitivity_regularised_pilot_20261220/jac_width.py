# -*- coding: utf-8 -*-
"""Jacobian norm across register widths: baseline and penalised models (6q, 8q checkpoints
from wider_reg.py; 4q numbers already known).

If the median input-Jacobian norm tracks the measured k=1.0 robustness across widths, the
sensitivity explanation is quantitative across a second axis.
"""
import os, sys, json
sys.path.insert(0, os.path.join(os.environ['TEMP'], 'lo_render', 'pylib'))
import numpy as np
import torch

OUT = os.path.dirname(os.path.abspath(__file__))
PACK = r"H:\工程模型算法开发\量子编程\Yeast_QMI_Reproducibility_Package"
CACHE = os.path.join(PACK, "quantum_contribution_screen_v2")
sys.path.insert(0, PACK)
from qmi_followup import Circuit

torch.set_num_threads(8)
SEEDS = (1781, 1782, 1783)
val = torch.from_numpy(np.load(os.path.join(CACHE, "val_features.npy"))).float()
N = 1024
PROBES = 16


def jac_median(m, seed):
    xs = val[:N, 0].float().clone().requires_grad_(True)
    acc = torch.zeros(N)
    gen = torch.Generator().manual_seed(seed)
    for k in range(PROBES):
        f = m.quantum_features(xs)
        v = torch.randn(f.shape, generator=gen)
        g = torch.autograd.grad((f * v).sum(), xs, retain_graph=(k < PROBES - 1))[0]
        acc += g.pow(2).sum(1)
    return float((acc / PROBES).sqrt().median())


out = {}
for wires in (6, 8):
    for arm in ("baseline", "jacpen001"):
        out[f"{wires}_{arm}"] = []
        for s in SEEDS:
            m = Circuit(wires, 2, "ring", wires)
            m.load_state_dict(torch.load(os.path.join(OUT, f"w{wires}_{arm}_{s}.pt"), weights_only=True))
            jm = jac_median(m, s)
            out[f"{wires}_{arm}"].append(jm)
            print(f"{wires}q {arm:9s} seed {s}: jac median {jm:.3f}", flush=True)

with open(os.path.join(OUT, "jac_width.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print("saved jac_width.json")
