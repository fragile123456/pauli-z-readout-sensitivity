# -*- coding: utf-8 -*-
"""Does the Jacobian penalty generalise to wider registers (6 and 8 qubits)?

Same protocol as the wider-register screen: qmi.Circuit(wires, 2, "ring", wires),
8 epochs, head seeds 1781-1783, frozen Md1 features.
Arms: baseline vs jacpen001 (lambda = 0.001, same absolute value as the 4-qubit arm).
Evaluated: validation accuracy, clean and at k = 1.0; Jacobian median.
"""
import os, sys, json, time
sys.path.insert(0, os.path.join(os.environ['TEMP'], 'lo_render', 'pylib'))
import numpy as np
import torch
import torch.nn.functional as F

ROOT = r"C:\Users\Administrator\Desktop\量子投稿"
OUT = os.path.dirname(os.path.abspath(__file__))
PACK = r"H:\工程模型算法开发\量子编程\Yeast_QMI_Reproducibility_Package"
CACHE = os.path.join(PACK, "quantum_contribution_screen_v2")
sys.path.insert(0, PACK)
from qmi_followup import Circuit

torch.set_num_threads(8)
SEEDS = (1781, 1782, 1783)
SIGMA = 0.291
LAM = 0.001

train = torch.from_numpy(np.load(os.path.join(CACHE, "train_features.npy"))).float()
val = torch.from_numpy(np.load(os.path.join(CACHE, "val_features.npy"))).float()
with np.load(os.path.join(PACK, "train.npz"), allow_pickle=False) as d:
    labels = torch.as_tensor(d["y"], dtype=torch.long)
with np.load(os.path.join(PACK, "val.npz"), allow_pickle=False) as d:
    y = d["y"]


def eval_acc(m, x):
    with torch.inference_mode():
        logits = torch.cat([m.readout(m.quantum_features(x[i:i + 256].flatten(0, 1))).view(-1, 4, 12).mean(1)
                            for i in range(0, len(x), 256)])
    return float(100 * (logits.argmax(1).numpy() == y).mean())


def train_arm(arm, wires, seed):
    torch.manual_seed(seed)
    m = Circuit(wires, 2, "ring", wires)
    opt = torch.optim.AdamW(m.parameters(), lr=0.003, weight_decay=0.0001)
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(8):
        perm = torch.randperm(len(train), generator=gen)
        for idx in perm.split(1024):
            views = torch.randint(4, (len(idx),), generator=gen)
            xb = train[idx, views].float()
            if arm == "baseline":
                loss = F.cross_entropy(m(xb), labels[idx])
            else:
                xx = xb.detach().clone().requires_grad_(True)
                f = m.quantum_features(xx)
                v = torch.randn(f.shape, generator=gen)
                g = torch.autograd.grad((f * v).sum(), xx, create_graph=True)[0]
                pen = g.pow(2).sum(1).mean()
                loss = F.cross_entropy(m.readout(f), labels[idx]) + LAM * pen
            opt.zero_grad(set_to_none=True)
            loss.backward(); opt.step()
    return m


out = {}
for wires in (6, 8):
    out[str(wires)] = {}
    for arm in ("baseline", "jacpen001"):
        out[str(wires)][arm] = {}
        for s in SEEDS:
            t0 = time.time()
            m = train_arm(arm, wires, s)
            a = eval_acc(m, val)
            g = torch.Generator().manual_seed(9000 + s)
            xn = val + torch.randn(val.shape, generator=g) * SIGMA
            ac = eval_acc(m, xn)
            out[str(wires)][arm][str(s)] = {"clean": a, "k1": ac}
            torch.save(m.state_dict(), os.path.join(OUT, f"w{wires}_{arm}_{s}.pt"))
            print(f"wires {wires} {arm:9s} seed {s}: clean {a:.3f}  k1 {ac:.3f}  ({time.time()-t0:.0f}s)", flush=True)
            with open(os.path.join(OUT, "wider_reg_results.json"), "w", encoding="utf-8") as fh:
                json.dump(out, fh, ensure_ascii=False, indent=1)
print("saved wider_reg_results.json")
