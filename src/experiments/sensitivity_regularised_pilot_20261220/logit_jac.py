# -*- coding: utf-8 -*-
"""Logit-level input Jacobian: ||d logits / d x||_F (12 x 384) for baseline quantum,
matched classical, and jacpen001 (4-qubit, 3 seeds, 1024 validation samples view 0).

For a linear readout z = W f(x), J_logit = W J_feature; its Frobenius norm controls the
first-order change of the logits under a Gaussian input perturbation.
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


def logit_jac_norm(m, featfn, seed):
    xs = sub.clone().requires_grad_(True)
    gen = torch.Generator().manual_seed(seed)
    acc = torch.zeros(len(xs))
    for k in range(PROBES):
        z = m.readout(featfn(m, xs))
        v = torch.randn(z.shape, generator=gen)
        g = torch.autograd.grad((z * v).sum(), xs, retain_graph=(k < PROBES - 1))[0]
        acc += g.pow(2).sum(1)
    return (acc / PROBES).sqrt().numpy()


out = {}
for s in SEEDS:
    q = Circuit(4, 2, "ring", 4)
    q.load_state_dict(torch.load(os.path.join(PILOT, f"circuit_exact_{s}.pt"), weights_only=True))
    j = Circuit(4, 2, "ring", 4)
    j.load_state_dict(torch.load(os.path.join(OUT, f"confirm_jacpen001_{s}.pt"), weights_only=True))
    c = ClassicalCorrelator(complete=True)
    c.load_state_dict(torch.load(os.path.join(SENS, f"classical_{s}.pt"), weights_only=True))
    nq = logit_jac_norm(q, lambda m, x: m.quantum_features(x), s)
    nj = logit_jac_norm(j, lambda m, x: m.quantum_features(x), s)
    nc = logit_jac_norm(c, classical_features, s)
    out[str(s)] = {"quantum": float(np.median(nq)), "jacpen001": float(np.median(nj)),
                   "classical": float(np.median(nc))}
    print(s, out[str(s)], "ratio q/c", out[str(s)]["quantum"] / out[str(s)]["classical"], flush=True)

with open(os.path.join(OUT, "logit_jacobian.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print("saved logit_jacobian.json")
