# -*- coding: utf-8 -*-
"""Feature-corruption probe for the same six models (3 seeds x quantum/classical).

Adds one Gaussian realisation scaled as k * 0.291 to the validation features (all views),
identical realisation for both heads. Reproduces (or not) the robustness gap and links it
to the Jacobian ratio measured in sensitivity_pilot.py.
"""
import os, sys, json
sys.path.insert(0, os.path.join(os.environ['TEMP'], 'lo_render', 'pylib'))
import numpy as np
import torch

ROOT = r"H:\工程模型算法开发\量子编程\Yeast_QMI_Reproducibility_Package"
CACHE = os.path.join(ROOT, "quantum_contribution_screen_v2")
OUT = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.join(os.path.dirname(OUT), "shot_noise_aware_pilot_20261220")
sys.path.insert(0, ROOT)
from qmi_followup import Circuit, ClassicalCorrelator

torch.set_num_threads(8)
SEEDS = (1781, 1782, 1783)
KS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
SIGMA = 0.291

val = torch.from_numpy(np.load(os.path.join(CACHE, "val_features.npy"))).float()
with np.load(os.path.join(ROOT, "val.npz"), allow_pickle=False) as d:
    y = d["y"]


@torch.inference_mode()
def acc_q(m, x):
    logits = torch.cat([m.readout(m.quantum_features(x[i:i + 512].flatten(0, 1))).view(-1, 4, 12).mean(1)
                        for i in range(0, len(x), 512)])
    return float(100 * (logits.argmax(1).numpy() == y).mean())


@torch.inference_mode()
def acc_c(m, x):
    n = 4
    def feat(z):
        u = torch.tanh(m.transform(torch.tanh(m.input_map(z))))
        cols = [u[:, [i for i in range(n) if s & (1 << i)]].prod(1) for s in range(1, 1 << n)]
        return torch.stack(cols, 1)
    logits = torch.cat([m.readout(feat(x[i:i + 512].flatten(0, 1))).view(-1, 4, 12).mean(1)
                        for i in range(0, len(x), 512)])
    return float(100 * (logits.argmax(1).numpy() == y).mean())


qs = {}
cs = {}
for s in SEEDS:
    m = Circuit(4, 2, "ring", 4)
    m.load_state_dict(torch.load(os.path.join(PILOT, f"circuit_exact_{s}.pt"), weights_only=True))
    qs[s] = m
    c = ClassicalCorrelator(complete=True)
    c.load_state_dict(torch.load(os.path.join(OUT, f"classical_{s}.pt"), weights_only=True))
    cs[s] = c

out = {"sigma": SIGMA, "ks": KS, "seeds": {}}
for s in SEEDS:
    out["seeds"][str(s)] = {"quantum": {}, "classical": {}}

for k in KS:
    for s in SEEDS:
        reps_q, reps_c = [], []
        for rep in range(3):
            g = torch.Generator().manual_seed(9000 + s + rep)
            noise = torch.randn(val.shape, generator=g) * (k * SIGMA)
            x = val + noise
            reps_q.append(acc_q(qs[s], x))
            reps_c.append(acc_c(cs[s], x))
        out["seeds"][str(s)]["quantum"][str(k)] = float(np.mean(reps_q))
        out["seeds"][str(s)]["classical"][str(k)] = float(np.mean(reps_c))
    print(f"k={k}: q " + " ".join(f"{out['seeds'][str(s)]['quantum'][str(k)]:.2f}" for s in SEEDS)
          + " | c " + " ".join(f"{out['seeds'][str(s)]['classical'][str(k)]:.2f}" for s in SEEDS), flush=True)

with open(os.path.join(OUT, "corruption_probe.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("saved corruption_probe.json")
