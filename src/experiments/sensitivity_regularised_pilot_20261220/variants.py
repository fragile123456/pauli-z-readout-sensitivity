# -*- coding: utf-8 -*-
"""Sensitivity-regularised training variants for the 4-qubit Pauli-Z correlator readout.

Arms (seed 1781 screening):
  baseline  : existing exact-trained quantum model (from shot-noise pilot)
  noise     : add Gaussian input noise sigma=0.291 during training (augmentation)
  scale05   : angle encoding scaled by 0.5 (pi*tanh -> 0.5*pi*tanh)
  jacpen01  : CE + 0.01 * mean ||d f / d x||_F^2 (random-projection estimator, create_graph)
  jacpen001 : same with lambda 0.001

Evaluated: exact validation accuracy, corruption k=1.0 accuracy, Jacobian median.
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
import qmi_followup as qf
from qmi_followup import Circuit

torch.set_num_threads(8)
SEED = 1781

train = torch.from_numpy(np.load(os.path.join(CACHE, "train_features.npy"))).float()
val = torch.from_numpy(np.load(os.path.join(CACHE, "val_features.npy"))).float()
with np.load(os.path.join(ROOT, "train.npz"), allow_pickle=False) as d:
    labels = torch.as_tensor(d["y"], dtype=torch.long)
with np.load(os.path.join(ROOT, "val.npz"), allow_pickle=False) as d:
    y = d["y"]


class CircuitScaled(Circuit):
    def __init__(self, wires, depth, topology, order, scale=1.0):
        super().__init__(wires, depth, topology, order)
        self.scale = float(scale)

    def statevector(self, x):
        angles = self.scale * torch.pi * torch.tanh(self.input_map(x))
        state = torch.zeros((len(x), 2 ** self.n), device=x.device, dtype=torch.complex64)
        state[:, 0] = 1
        for layer in self.theta:
            for wire in range(self.n):
                state = qf.ry(state, angles[:, wire] + layer[wire, 0], wire, self.n)
            phase = -0.5 * (layer[:, 1] @ self.wire_signs)
            state = (state * torch.complex(phase.cos(), phase.sin())).index_select(1, self.permutation)
        return state


@torch.inference_mode()
def eval_acc(m, x=None):
    if x is None:
        x = val
    logits = torch.cat([m.readout(m.quantum_features(x[i:i + 512].flatten(0, 1))).view(-1, 4, 12).mean(1)
                        for i in range(0, len(x), 512)])
    return float(100 * (logits.argmax(1).numpy() == y).mean())


def jac_median(m, n=1024, probes=24):
    xs = val[:n, 0].float().clone().requires_grad_(True)
    acc = torch.zeros(n)
    gen = torch.Generator().manual_seed(SEED)
    for k in range(probes):
        f = m.quantum_features(xs)
        v = torch.randn(f.shape, generator=gen)
        g = torch.autograd.grad((f * v).sum(), xs, retain_graph=(k < probes - 1))[0]
        acc += g.pow(2).sum(1)
    return float((acc / probes).sqrt().median())


def train_arm(arm, lam=0.0):
    torch.manual_seed(SEED)
    if arm == "scale05":
        m = CircuitScaled(4, 2, "ring", 4, scale=0.5)
    else:
        m = Circuit(4, 2, "ring", 4)
    opt = torch.optim.AdamW(m.parameters(), lr=0.003, weight_decay=0.0001)
    gen = torch.Generator().manual_seed(SEED)
    for epoch in range(8):
        perm = torch.randperm(len(train), generator=gen)
        for idx in perm.split(1024):
            views = torch.randint(4, (len(idx),), generator=gen)
            xb = train[idx, views].float()
            if arm == "noise":
                xb = xb + 0.291 * torch.randn(xb.shape, generator=gen)
                loss = F.cross_entropy(m(xb), labels[idx])
            elif arm.startswith("jacpen"):
                xx = xb.detach().clone().requires_grad_(True)
                f = m.quantum_features(xx)
                v = torch.randn(f.shape, generator=gen)
                g = torch.autograd.grad((f * v).sum(), xx, create_graph=True)[0]
                pen = g.pow(2).sum(1).mean()
                loss = F.cross_entropy(m.readout(f), labels[idx]) + lam * pen
            else:
                loss = F.cross_entropy(m(xb), labels[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward(); opt.step()
    return m


ARMS = [("baseline", 0.0), ("noise", 0.0), ("scale05", 0.0), ("jacpen01", 0.01), ("jacpen001", 0.001)]
out = {}

# baseline model = pilot exact 1781
base = Circuit(4, 2, "ring", 4)
base.load_state_dict(torch.load(os.path.join(PILOT, "circuit_exact_1781.pt"), weights_only=True))

for arm, lam in ARMS:
    t = time.time()
    if arm == "baseline":
        m = base
    else:
        m = train_arm(arm, lam)
    a = eval_acc(m)
    j = jac_median(m)
    # corruption k=1.0 (same realisation as corruption_probe seed 1781)
    g = torch.Generator().manual_seed(9000 + SEED + 0)
    xn = val + torch.randn(val.shape, generator=g) * 0.291
    ac = eval_acc(m, xn)
    out[arm] = {"accuracy": a, "jac_median": j, "corrupt_k1": ac, "time_s": round(time.time() - t, 1)}
    torch.save(m.state_dict(), os.path.join(OUT, f"variant_{arm}_{SEED}.pt"))
    print(f"{arm:10s} acc {a:.3f}  jac {j:.4f}  corrupt_k1 {ac:.3f}  ({time.time()-t:.0f}s)", flush=True)

with open(os.path.join(OUT, "variants_screening_1781.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("saved")
