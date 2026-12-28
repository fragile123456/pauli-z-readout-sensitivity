# -*- coding: utf-8 -*-
"""Does the Jacobian penalty generalise to the other two frozen encoders (1782, 1783)?

For each encoder: 3 head seeds x {baseline, jacpen001}; validation accuracy clean and at k=1.0.
"""
import os, sys, json, time, gc
sys.path.insert(0, os.path.join(os.environ['TEMP'], 'lo_render', 'pylib'))
import numpy as np
import torch
import torch.nn.functional as F

ROOT = r"C:\Users\Administrator\Desktop\量子投稿"
REP = os.path.join(ROOT, "实验", "encoder_seed_replication_20261213")
OUT = os.path.dirname(os.path.abspath(__file__))
PACK = r"H:\工程模型算法开发\量子编程\Yeast_QMI_Reproducibility_Package"
sys.path.insert(0, PACK)
from qmi_followup import Circuit

torch.set_num_threads(8)
HEAD_SEEDS = (1781, 1782, 1783)
SIGMA = 0.291

with np.load(os.path.join(PACK, "train.npz"), allow_pickle=False) as d:
    labels = torch.as_tensor(d["y"], dtype=torch.long)
with np.load(os.path.join(PACK, "val.npz"), allow_pickle=False) as d:
    y = d["y"]


def eval_acc(m, x):
    with torch.inference_mode():
        logits = torch.cat([m.readout(m.quantum_features(x[i:i + 512].flatten(0, 1))).view(-1, 4, 12).mean(1)
                            for i in range(0, len(x), 512)])
    return float(100 * (logits.argmax(1).numpy() == y).mean())


def train_arm(arm, head_seed, train, lam=0.001):
    torch.manual_seed(head_seed)
    m = Circuit(4, 2, "ring", 4)
    opt = torch.optim.AdamW(m.parameters(), lr=0.003, weight_decay=0.0001)
    gen = torch.Generator().manual_seed(head_seed)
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
                loss = F.cross_entropy(m.readout(f), labels[idx]) + lam * pen
            opt.zero_grad(set_to_none=True)
            loss.backward(); opt.step()
    return m


out = {}
for enc in (1782, 1783):
    tr = torch.from_numpy(np.load(os.path.join(REP, f"train_feat_{enc}.npy"))).float()
    va = torch.from_numpy(np.load(os.path.join(REP, f"val_feat_{enc}.npy"))).float()
    out[str(enc)] = {}
    for arm in ("baseline", "jacpen001"):
        out[str(enc)][arm] = {}
        for hs in HEAD_SEEDS:
            t0 = time.time()
            m = train_arm(arm, hs, tr)
            a = eval_acc(m, va)
            g = torch.Generator().manual_seed(9000 + hs)
            xn = va + torch.randn(va.shape, generator=g) * SIGMA
            ac = eval_acc(m, xn)
            out[str(enc)][arm][str(hs)] = {"clean": a, "k1": ac}
            print(f"enc {enc} {arm:9s} head {hs}: clean {a:.3f}  k1 {ac:.3f}  ({time.time()-t0:.0f}s)", flush=True)
            torch.save(m.state_dict(), os.path.join(OUT, f"enc{enc}_{arm}_{hs}.pt"))
            with open(os.path.join(OUT, "encoder_reg_results.json"), "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, indent=1)
    del tr, va; gc.collect()

print("saved encoder_reg_results.json")
