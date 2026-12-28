# -*- coding: utf-8 -*-
"""Evaluate baseline vs jacpen001 (lambda=0.001) quantum readout on the official test set.

Baseline models: shot_noise_aware_pilot_20261220/circuit_exact_{seed}.pt
Regularised   : sensitivity_regularised_pilot_20261220/confirm_jacpen001_{seed}.pt
Test: official_test_readout_20261206/test_features.npy (12500,4,384), labels in predictions.npz
"""
import os, sys, json
sys.path.insert(0, os.path.join(os.environ['TEMP'], 'lo_render', 'pylib'))
import numpy as np
import torch

ROOT = r"H:\工程模型算法开发\量子编程\Yeast_QMI_Reproducibility_Package"
T = os.path.join(ROOT, "official_test_readout_20261206")
OUT = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.join(os.path.dirname(OUT), "shot_noise_aware_pilot_20261220")
sys.path.insert(0, ROOT)
from qmi_followup import Circuit

torch.set_num_threads(8)
SEEDS = (1781, 1782, 1783)
SIGMA = 0.291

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
    mr = Circuit(4, 2, "ring", 4)
    mr.load_state_dict(torch.load(os.path.join(OUT, f"confirm_jacpen001_{s}.pt"), weights_only=True))
    for name, m in (("baseline", mb), ("jacpen001", mr)):
        a = acc(m, test)
        ks = {}
        for k in (0.2, 0.4, 0.6, 0.8, 1.0):
            vals = []
            for rep in range(3):
                g = torch.Generator().manual_seed(9000 + s + rep)
                xn = test + torch.randn(test.shape, generator=g) * (k * SIGMA)
                vals.append(acc(m, xn))
            ks[str(k)] = float(np.mean(vals))
        out[name][str(s)] = {"test_acc": a, "corrupt": ks}
        print(f"{name:9s} seed {s}: test acc {a:.3f}  corrupt {ks}", flush=True)

with open(os.path.join(OUT, "test_eval.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("saved test_eval.json")
