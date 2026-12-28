# -*- coding: utf-8 -*-
"""5-seed classical controls: classical + Jacobian penalty (lambda=.004) and classical + noise augmentation (sigma=.291)."""
import os, sys, json, time
sys.path.insert(0, os.path.join(os.environ['TEMP'], 'lo_render', 'pylib'))
import numpy as np
import torch
import torch.nn.functional as F

ROOT = r"H:\工程模型算法开发\量子编程\Yeast_QMI_Reproducibility_Package"
CACHE = os.path.join(ROOT, "quantum_contribution_screen_v2")
T = os.path.join(ROOT, "official_test_readout_20261206")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "实验", "sensitivity_regularised_pilot_20261220")
sys.path.insert(0, ROOT)
from qmi_followup import ClassicalCorrelator

torch.set_num_threads(8)
SEEDS = (1781, 1782, 1783, 1784, 1785)
train = torch.from_numpy(np.load(os.path.join(CACHE, "train_features.npy"))).float()
test = torch.from_numpy(np.load(os.path.join(T, "test_features.npy"))).float()
with np.load(os.path.join(ROOT, "train.npz"), allow_pickle=False) as d:
    labels = torch.as_tensor(d["y"], dtype=torch.long)
with np.load(os.path.join(T, "predictions.npz"), allow_pickle=False) as d:
    y = d["labels"]


def cf(m, x):
    u = torch.tanh(m.transform(torch.tanh(m.input_map(x))))
    n = m.n
    return torch.stack([u[:, [i for i in range(n) if s & (1 << i)]].prod(1) for s in range(1, 1 << n)], 1)


@torch.inference_mode()
def acc(m, x):
    lg = torch.cat([m.readout(cf(m, x[i:i + 512].flatten(0, 1))).view(-1, 4, 12).mean(1)
                    for i in range(0, len(x), 512)])
    return float(100 * (lg.argmax(1).numpy() == y).mean())


def train_model(seed, mode):
    torch.manual_seed(seed)
    m = ClassicalCorrelator(complete=True)
    torch.nn.init.eye_(m.transform.weight)
    opt = torch.optim.AdamW(m.parameters(), lr=0.003, weight_decay=0.0001)
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(8):
        perm = torch.randperm(len(train), generator=gen)
        for idx in perm.split(1024):
            views = torch.randint(4, (len(idx),), generator=gen)
            xb = train[idx, views].float()
            if mode == 'noise':
                xb = xb + 0.291 * torch.randn(xb.shape, generator=gen)
                loss = F.cross_entropy(m(xb), labels[idx])
            else:
                xx = xb.detach().clone().requires_grad_(True)
                f = cf(m, xx); logits = m.readout(f)
                v = torch.randn(f.shape, generator=gen)
                g = torch.autograd.grad((f * v).sum(), xx, create_graph=True)[0]
                loss = F.cross_entropy(logits, labels[idx]) + 0.004 * g.pow(2).sum(1).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return m


out = {"classical_jacpen004": {}, "classical_noise": {}}
for arm in ("classical_jacpen004", "classical_noise"):
    for s in SEEDS:
        t0 = time.time(); m = train_model(s, 'noise' if arm == 'classical_noise' else 'jacpen')
        a = acc(m, test); k1 = []
        for rep in range(3):
            g = torch.Generator().manual_seed(9000 + s + rep)
            xn = test + torch.randn(test.shape, generator=g) * 0.291
            k1.append(acc(m, xn))
        out[arm][str(s)] = {"test_acc": a, "k1": float(np.mean(k1))}
        torch.save(m.state_dict(), os.path.join(OUT, f"{arm}_{s}.pt"))
        print(arm, s, out[arm][str(s)], "%.0fs" % (time.time() - t0), flush=True)
json.dump(out, open(os.path.join(OUT, "classical_regularized_5seed.json"), "w"), indent=1)
for arm in out:
    print(arm, 'clean %.3f k1 %.3f' % (np.mean([out[arm][str(s)]['test_acc'] for s in SEEDS]),
                                        np.mean([out[arm][str(s)]['k1'] for s in SEEDS])))
print('done')
