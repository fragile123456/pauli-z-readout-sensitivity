# -*- coding: utf-8 -*-
"""Two more training seeds (1784, 1785) for baseline and jacpen001 on the official test."""
import os, sys, json, time
sys.path.insert(0, os.path.join(os.environ['TEMP'], 'lo_render', 'pylib'))
import numpy as np
import torch
import torch.nn.functional as F

OUT = os.path.dirname(os.path.abspath(__file__))
PACK = r"H:\工程模型算法开发\量子编程\Yeast_QMI_Reproducibility_Package"
CACHE = os.path.join(PACK, "quantum_contribution_screen_v2")
T = os.path.join(PACK, "official_test_readout_20261206")
sys.path.insert(0, PACK)
from qmi_followup import Circuit

torch.set_num_threads(8)
NEW = (1784, 1785)
train = torch.from_numpy(np.load(os.path.join(CACHE, "train_features.npy"))).float()
test = torch.from_numpy(np.load(os.path.join(T, "test_features.npy"))).float()
with np.load(os.path.join(PACK, "train.npz"), allow_pickle=False) as d:
    labels = torch.as_tensor(d["y"], dtype=torch.long)
with np.load(os.path.join(T, "predictions.npz"), allow_pickle=False) as d:
    y = d["labels"]

@torch.inference_mode()
def acc(m, x):
    logits = torch.cat([m.readout(m.quantum_features(x[i:i + 512].flatten(0, 1))).view(-1, 4, 12).mean(1)
                        for i in range(0, len(x), 512)])
    return float(100 * (logits.argmax(1).numpy() == y).mean())

def train_arm(arm, seed):
    torch.manual_seed(seed)
    m = Circuit(4, 2, "ring", 4)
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
                loss = F.cross_entropy(m.readout(f), labels[idx]) + 0.001 * g.pow(2).sum(1).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return m

out = {}
for s in NEW:
    out[str(s)] = {}
    for arm in ("baseline", "jacpen001"):
        t = time.time()
        m = train_arm(arm, s)
        a = acc(m, test)
        g = torch.Generator().manual_seed(9000 + s)
        xn = test + torch.randn(test.shape, generator=g) * 0.291
        ac = acc(m, xn)
        out[str(s)][arm] = {"clean": a, "k1": ac}
        torch.save(m.state_dict(), os.path.join(OUT, f"extra_{arm}_{s}.pt"))
        print(f"seed {s} {arm}: clean {a:.3f} k1 {ac:.3f} ({time.time()-t:.0f}s)", flush=True)

with open(os.path.join(OUT, "extra_seeds.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print("saved extra_seeds.json")
