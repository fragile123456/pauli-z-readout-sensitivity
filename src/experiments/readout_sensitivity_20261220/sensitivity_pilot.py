# -*- coding: utf-8 -*-
"""Sensitivity analysis: quantum Pauli-Z correlator readout vs parameter-matched classical
polynomial head, both 1,748 parameters, same training protocol.

Step 1: train the matched classical head for seeds 1781-1783 (same schedule as the quantum arm).
Step 2: input-Jacobian Frobenius norm of the 15 readout features w.r.t. the 384 input features
        (unbiased estimator: E||J^T v||^2 = ||J||_F^2 for v ~ N(0, I_15)).
Step 3: feature perturbation probe at k * 0.291 gaussian noise (same realisation for both heads).
"""
import os, sys, json, time
sys.path.insert(0, os.path.join(os.environ['TEMP'], 'lo_render', 'pylib'))
import numpy as np
import torch
import torch.nn.functional as F

ROOT = r"H:\工程模型算法开发\量子编程\Yeast_QMI_Reproducibility_Package"
CACHE = os.path.join(ROOT, "quantum_contribution_screen_v2")
OUT = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.join(os.path.dirname(OUT), "shot_noise_aware_pilot_20261220")
sys.path.insert(0, ROOT)
from qmi_followup import Circuit, ClassicalCorrelator

torch.set_num_threads(8)
SEEDS = (1781, 1782, 1783)

train = torch.from_numpy(np.load(os.path.join(CACHE, "train_features.npy"))).float()
val = torch.from_numpy(np.load(os.path.join(CACHE, "val_features.npy"))).float()
with np.load(os.path.join(ROOT, "train.npz"), allow_pickle=False) as d:
    labels = torch.as_tensor(d["y"], dtype=torch.long)
with np.load(os.path.join(ROOT, "val.npz"), allow_pickle=False) as d:
    y = d["y"]


def train_classical(seed):
    torch.manual_seed(seed)
    m = ClassicalCorrelator(complete=True)
    torch.nn.init.eye_(m.transform.weight)
    assert sum(p.numel() for p in m.parameters()) == 1748
    opt = torch.optim.AdamW(m.parameters(), lr=0.003, weight_decay=0.0001)
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(8):
        perm = torch.randperm(len(train), generator=gen)
        for idx in perm.split(1024):
            views = torch.randint(4, (len(idx),), generator=gen)
            xb = train[idx, views].float()
            loss = F.cross_entropy(m(xb), labels[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward(); opt.step()
    return m


def classical_features(m, x):
    h = torch.tanh(m.input_map(x))
    u = torch.tanh(m.transform(h))
    n = m.n
    cols = []
    for subset in range(1, 1 << n):
        sel = [i for i in range(n) if subset & (1 << i)]
        cols.append(u[:, sel].prod(1))
    return torch.stack(cols, 1)


@torch.inference_mode()
def accuracy(m, featfn):
    logits = torch.cat([m.readout(featfn(m, val[i:i + 512].flatten(0, 1).float())).view(-1, 4, 12).mean(1)
                        for i in range(0, len(val), 512)])
    return float(100 * (logits.argmax(1).numpy() == y).mean())


def jacobian_frob(m, featfn, xs, n_probe=24, seed=0):
    """xs: (N,384). returns per-sample ||J||_F estimate."""
    xs = xs.clone().requires_grad_(True)
    gen = torch.Generator().manual_seed(seed)
    acc = torch.zeros(len(xs))
    for k in range(n_probe):
        f = featfn(m, xs)                      # (N,15)
        v = torch.randn(f.shape, generator=gen)
        g = torch.autograd.grad((f * v).sum(), xs, retain_graph=(k < n_probe - 1))[0]
        acc += g.pow(2).sum(1)
    return (acc / n_probe).sqrt()


results = {"protocol": {"seeds": list(SEEDS), "epochs": 8, "batch": 1024,
                        "jac_samples": 1024, "jac_probes": 24, "noise_std": 0.291},
           "seeds": {}}

t0 = time.time()
class_models = {}
for s in SEEDS:
    ta = time.time()
    m = train_classical(s)
    a = accuracy(m, classical_features)
    class_models[s] = m
    torch.save(m.state_dict(), os.path.join(OUT, f"classical_{s}.pt"))
    print(f"[classical {s}] accuracy {a:.3f}%  ({time.time()-ta:.0f}s)", flush=True)
    results["seeds"].setdefault(str(s), {})["classical_acc"] = a

# quantum models from the pilot
q_models = {}
for s in SEEDS:
    m = Circuit(4, 2, "ring", 4)
    m.load_state_dict(torch.load(os.path.join(PILOT, f"circuit_exact_{s}.pt"), weights_only=True))
    q_models[s] = m
    a = accuracy(m, lambda mm, x: mm.quantum_features(x))
    results["seeds"].setdefault(str(s), {})["quantum_acc"] = a
    print(f"[quantum {s}] accuracy {a:.3f}%", flush=True)

# ---- Jacobian norms on a 1024-sample validation subset (view 0) ----
sub = val[:1024, 0].float()
for s in SEEDS:
    jq = jacobian_frob(q_models[s], lambda mm, x: mm.quantum_features(x), sub, seed=s)
    jc = jacobian_frob(class_models[s], classical_features, sub, seed=s)
    results["seeds"][str(s)]["jac_quantum_median"] = float(jq.median())
    results["seeds"][str(s)]["jac_classical_median"] = float(jc.median())
    results["seeds"][str(s)]["jac_quantum_mean"] = float(jq.mean())
    results["seeds"][str(s)]["jac_classical_mean"] = float(jc.mean())
    print(f"seed {s}: Jacobian Frobenius median  quantum {float(jq.median()):.4f}  classical {float(jc.median()):.4f}  ratio {float(jq.median()/jc.median()):.2f}x", flush=True)

with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1)
print("saved results.json  (%.0fs)" % (time.time() - t0))
