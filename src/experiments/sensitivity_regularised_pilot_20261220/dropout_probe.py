# -*- coding: utf-8 -*-
"""Second perturbation type: feature dropout (randomly zero a fraction p of the 384 features).

Baseline (retrained reference) vs jacpen001, official test, 3 seeds, 3 mask repeats.
"""
import os, sys, json
sys.path.insert(0, os.path.join(os.environ['TEMP'], 'lo_render', 'pylib'))
import numpy as np
import torch

OUT = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.join(os.path.dirname(OUT), "shot_noise_aware_pilot_20261220")
PACK = r"H:\工程模型算法开发\量子编程\Yeast_QMI_Reproducibility_Package"
T = os.path.join(PACK, "official_test_readout_20261206")
sys.path.insert(0, PACK)
from qmi_followup import Circuit

torch.set_num_threads(8)
SEEDS = (1781, 1782, 1783)
PS = [0.05, 0.1, 0.2, 0.3]
test = torch.from_numpy(np.load(os.path.join(T, "test_features.npy"))).float()
with np.load(os.path.join(T, "predictions.npz"), allow_pickle=False) as d:
    y = d["labels"]


@torch.inference_mode()
def acc(m, x):
    logits = torch.cat([m.readout(m.quantum_features(x[i:i + 512].flatten(0, 1))).view(-1, 4, 12).mean(1)
                        for i in range(0, len(x), 512)])
    return float(100 * (logits.argmax(1).numpy() == y).mean())


out = {"baseline": {}, "jacpen001": {}}
for s in SEEDS:
    mb = Circuit(4, 2, "ring", 4)
    mb.load_state_dict(torch.load(os.path.join(PILOT, f"circuit_exact_{s}.pt"), weights_only=True))
    mj = Circuit(4, 2, "ring", 4)
    mj.load_state_dict(torch.load(os.path.join(OUT, f"confirm_jacpen001_{s}.pt"), weights_only=True))
    for name, m in (("baseline", mb), ("jacpen001", mj)):
        out[name][str(s)] = {}
        for p in PS:
            vals = []
            for rep in range(3):
                g = torch.Generator().manual_seed(500 + s + rep * 13)
                mask = (torch.rand(test.shape, generator=g) >= p).float()
                xm = test * mask
                vals.append(acc(m, xm))
            out[name][str(s)][str(p)] = float(np.mean(vals))
        print(name, s, out[name][str(s)], flush=True)

with open(os.path.join(OUT, "dropout_probe.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print("saved dropout_probe.json")
