# -*- coding: utf-8 -*-
"""3-seed confirmation: can sensitivity regularisation remove the robustness collapse
of the 4-qubit Pauli-Z correlator readout without losing clean accuracy?

Arms: noise (gaussian input noise sigma=0.291), jacpen01 (lambda=0.01), jacpen001 (lambda=0.001)
Seeds: 1781, 1782, 1783.
Metrics: exact accuracy, corruption curve k in {0,0.2,0.4,0.6,0.8,1.0} (mean of 3 noise reps),
         Jacobian Frobenius median.
Baseline numbers come from readout_sensitivity_20261220/results.json and corruption_probe.json.
"""
import os, sys, json, time
sys.path.insert(0, os.path.join(os.environ['TEMP'], 'lo_render', 'pylib'))
import numpy as np
import torch
import torch.nn.functional as F

ROOT = r"H:\工程模型算法开发\量子编程\Yeast_QMI_Reproducibility_Package"
CACHE = os.path.join(ROOT, "quantum_contribution_screen_v2")
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from qmi_followup import Circuit

torch.set_num_threads(8)
SEEDS = (1781, 1782, 1783)
KS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
SIGMA = 0.291

train = torch.from_numpy(np.load(os.path.join(CACHE, "train_features.npy"))).float()
val = torch.from_numpy(np.load(os.path.join(CACHE, "val_features.npy"))).float()
with np.load(os.path.join(ROOT, "train.npz"), allow_pickle=False) as d:
    labels = torch.as_tensor(d["y"], dtype=torch.long)
with np.load(os.path.join(ROOT, "val.npz"), allow_pickle=False) as d:
    y = d["y"]


@torch.inference_mode()
def eval_acc(m, x):
    logits = torch.cat([m.readout(m.quantum_features(x[i:i + 512].flatten(0, 1))).view(-1, 4, 12).mean(1)
                        for i in range(0, len(x), 512)])
    return float(100 * (logits.argmax(1).numpy() == y).mean())


def jac_median(m, seed, n=1024, probes=24):
    xs = val[:n, 0].float().clone().requires_grad_(True)
    acc = torch.zeros(n)
    gen = torch.Generator().manual_seed(seed)
    for k in range(probes):
        f = m.quantum_features(xs)
        v = torch.randn(f.shape, generator=gen)
        g = torch.autograd.grad((f * v).sum(), xs, retain_graph=(k < probes - 1))[0]
        acc += g.pow(2).sum(1)
    return float((acc / probes).sqrt().median())


def train_arm(arm, lam, seed):
    torch.manual_seed(seed)
    m = Circuit(4, 2, "ring", 4)
    opt = torch.optim.AdamW(m.parameters(), lr=0.003, weight_decay=0.0001)
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(8):
        perm = torch.randperm(len(train), generator=gen)
        for idx in perm.split(1024):
            views = torch.randint(4, (len(idx),), generator=gen)
            xb = train[idx, views].float()
            if arm == "noise":
                xb = xb + SIGMA * torch.randn(xb.shape, generator=gen)
                loss = F.cross_entropy(m(xb), labels[idx])
            else:
                xx = xb.detach().clone().requires_grad_(True)
                f = m.quantum_features(xx)
                v = torch.randn(f.shape, generator=gen)
                g = torch.autograd.grad((f * v).sum(), xx, create_graph=True)[0]
                pen = g.pow(2).sum(1).mean()
                loss = F.cross_entropy(m.readout(f), labels[idx]) + lam * pen
            opt.zero_grad(set_to_none=True)
            loss.backward(); opt.step()
    return m


ARMS = [("noise", 0.0), ("jacpen01", 0.01), ("jacpen001", 0.001)]
out = {}
t0 = time.time()
for arm, lam in ARMS:
    out[arm] = {}
    for s in SEEDS:
        t = time.time()
        m = train_arm(arm, lam, s)
        a = eval_acc(m, val)
        j = jac_median(m, s)
        curve = {}
        for k in KS:
            accs = []
            for rep in range(3):
                g = torch.Generator().manual_seed(9000 + s + rep)
                xn = val + torch.randn(val.shape, generator=g) * (k * SIGMA)
                accs.append(eval_acc(m, xn))
            curve[str(k)] = float(np.mean(accs))
        out[arm][str(s)] = {"accuracy": a, "jac_median": j, "curve": curve}
        torch.save(m.state_dict(), os.path.join(OUT, f"confirm_{arm}_{s}.pt"))
        print(f"{arm:9s} seed {s}: acc {a:.3f} jac {j:.3f} corrupt {curve}", flush=True)
    with open(os.path.join(OUT, "confirm_results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

print("total %.0fs" % (time.time() - t0))
