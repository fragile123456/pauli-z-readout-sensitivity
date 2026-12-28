# -*- coding: utf-8 -*-
"""Bootstrap CI for the quantum/classical Jacobian-norm ratio (per-seed, 1024 samples).

Recomputes per-sample ||J||_F for the three baseline quantum heads and the three matched
classical heads, then bootstraps the ratio of medians over the 1024 samples.
"""
import os, sys, json
sys.path.insert(0, os.path.join(os.environ['TEMP'], 'lo_render', 'pylib'))
import numpy as np
import torch

OUT = os.path.dirname(os.path.abspath(__file__))
SENS = os.path.join(os.path.dirname(OUT), "readout_sensitivity_20261220")
PILOT = os.path.join(os.path.dirname(OUT), "shot_noise_aware_pilot_20261220")
PACK = r"H:\工程模型算法开发\量子编程\Yeast_QMI_Reproducibility_Package"
CACHE = os.path.join(PACK, "quantum_contribution_screen_v2")
sys.path.insert(0, PACK)
from qmi_followup import Circuit, ClassicalCorrelator

torch.set_num_threads(8)
SEEDS = (1781, 1782, 1783)
val = torch.from_numpy(np.load(os.path.join(CACHE, "val_features.npy"))).float()
sub = val[:1024, 0].float()
PROBES = 24


def classical_features(m, x):
    u = torch.tanh(m.transform(torch.tanh(m.input_map(x))))
    return torch.stack([u[:, [i for i in range(4) if s & (1 << i)]].prod(1) for s in range(1, 16)], 1)


def jac_norms(featfn, m, seed):
    xs = sub.clone().requires_grad_(True)
    gen = torch.Generator().manual_seed(seed)
    acc = torch.zeros(len(xs))
    for k in range(PROBES):
        f = featfn(m, xs)
        v = torch.randn(f.shape, generator=gen)
        g = torch.autograd.grad((f * v).sum(), xs, retain_graph=(k < PROBES - 1))[0]
        acc += g.pow(2).sum(1)
    return (acc / PROBES).sqrt().numpy()


def ratio_ci(jq, jc, n=4000, seed=7):
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(jq), size=(n, len(jq)))
    r = np.median(jq[idx], axis=1) / np.median(jc[idx], axis=1)
    return {"ratio": float(np.median(jq) / np.median(jc)),
            "ci95": [float(np.quantile(r, .025)), float(np.quantile(r, .975))]}


out = {}
for s in SEEDS:
    q = Circuit(4, 2, "ring", 4)
    q.load_state_dict(torch.load(os.path.join(PILOT, f"circuit_exact_{s}.pt"), weights_only=True))
    c = ClassicalCorrelator(complete=True)
    c.load_state_dict(torch.load(os.path.join(SENS, f"classical_{s}.pt"), weights_only=True))
    jq = jac_norms(lambda m, x: m.quantum_features(x), q, s)
    jc = jac_norms(classical_features, c, s)
    res = ratio_ci(jq, jc)
    out[str(s)] = res
    print(s, res, flush=True)

with open(os.path.join(OUT, "jacobian_ratio_ci.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print("saved jacobian_ratio_ci.json")
