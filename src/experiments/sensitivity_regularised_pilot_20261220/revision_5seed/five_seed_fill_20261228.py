# -*- coding: utf-8 -*-
"""Fill the missing seed-1784/1785 classical heads and evaluate all main arms on 5 seeds
with the same official-test protocol (clean + mean of 3 corruption draws)."""
import os, sys, json, time
sys.path.insert(0, os.path.join(os.environ['TEMP'], 'lo_render', 'pylib'))
import numpy as np
import torch
import torch.nn.functional as F

ROOT = r"H:\工程模型算法开发\量子编程\Yeast_QMI_Reproducibility_Package"
CACHE = os.path.join(ROOT, "quantum_contribution_screen_v2")
T = os.path.join(ROOT, "official_test_readout_20261206")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "实验", "sensitivity_regularised_pilot_20261220")
SENS = os.path.join(os.path.dirname(OUT), "readout_sensitivity_20261220")
PILOT = os.path.join(os.path.dirname(OUT), "shot_noise_aware_pilot_20261220")
sys.path.insert(0, ROOT)
from qmi_followup import Circuit, ClassicalCorrelator

torch.set_num_threads(8)
SEEDS = (1781, 1782, 1783, 1784, 1785)
test = torch.from_numpy(np.load(os.path.join(T, "test_features.npy"))).float()
with np.load(os.path.join(T, "predictions.npz"), allow_pickle=False) as d:
    y = d["labels"]
train = torch.from_numpy(np.load(os.path.join(CACHE, "train_features.npy"))).float()
with np.load(os.path.join(ROOT, "train.npz"), allow_pickle=False) as d:
    labels = torch.as_tensor(d["y"], dtype=torch.long)


def classical_features(m, x):
    u = torch.tanh(m.transform(torch.tanh(m.input_map(x))))
    n = m.n
    cols = [u[:, [i for i in range(n) if s & (1 << i)]].prod(1) for s in range(1, 1 << n)]
    return torch.stack(cols, 1)


@torch.inference_mode()
def acc_quantum(m, x):
    logits = torch.cat([m.readout(m.quantum_features(x[i:i + 512].flatten(0, 1))).view(-1, 4, 12).mean(1)
                        for i in range(0, len(x), 512)])
    return float(100 * (logits.argmax(1).numpy() == y).mean())


@torch.inference_mode()
def acc_classical(m, x):
    logits = torch.cat([m.readout(classical_features(m, x[i:i + 512].flatten(0, 1))).view(-1, 4, 12).mean(1)
                        for i in range(0, len(x), 512)])
    return float(100 * (logits.argmax(1).numpy() == y).mean())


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
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return m


# ---- train the two missing classical heads ---------------------------------
for s in (1784, 1785):
    p = os.path.join(SENS, f"classical_{s}.pt")
    if os.path.exists(p):
        print("classical ckpt exists", s); continue
    t0 = time.time(); m = train_classical(s)
    torch.save(m.state_dict(), p)
    print(f"trained classical {s} in {time.time()-t0:.0f}s", flush=True)

# ---- evaluate 5 seeds for baseline, jacpen001, classical -------------------
out = {"baseline": {}, "jacpen001": {}, "classical": {}, "NCSR": {}}
for s in SEEDS:
    mb = Circuit(4, 2, "ring", 4); mb.load_state_dict(torch.load(os.path.join(PILOT, f"circuit_exact_{s}.pt") if s <= 1783 else os.path.join(OUT, f"extra_baseline_{s}.pt"), weights_only=True)); mb.eval()
    a = acc_quantum(mb, test); vals = []
    for rep in range(3):
        g = torch.Generator().manual_seed(9000 + s + rep)
        xn = test + torch.randn(test.shape, generator=g) * 0.291
        vals.append(acc_quantum(mb, xn))
    out["baseline"][str(s)] = {"test_acc": a, "k1": float(np.mean(vals))}
    print("baseline", s, out["baseline"][str(s)], flush=True)

for s in SEEDS:
    mj = Circuit(4, 2, "ring", 4); mj.load_state_dict(torch.load(os.path.join(OUT, f"confirm_jacpen001_{s}.pt" if s <= 1783 else f"extra_jacpen001_{s}.pt"), weights_only=True)); mj.eval()
    a = acc_quantum(mj, test); vals = []
    for rep in range(3):
        g = torch.Generator().manual_seed(9000 + s + rep)
        xn = test + torch.randn(test.shape, generator=g) * 0.291
        vals.append(acc_quantum(mj, xn))
    out["jacpen001"][str(s)] = {"test_acc": a, "k1": float(np.mean(vals))}
    print("jacpen001", s, out["jacpen001"][str(s)], flush=True)

for s in SEEDS:
    mc = ClassicalCorrelator(complete=True); mc.load_state_dict(torch.load(os.path.join(SENS, f"classical_{s}.pt"), weights_only=True)); mc.eval()
    a = acc_classical(mc, test); vals = []
    for rep in range(3):
        g = torch.Generator().manual_seed(9000 + s + rep)
        xn = test + torch.randn(test.shape, generator=g) * 0.291
        vals.append(acc_classical(mc, xn))
    out["classical"][str(s)] = {"test_acc": a, "k1": float(np.mean(vals))}
    print("classical", s, out["classical"][str(s)], flush=True)

nj = json.load(open(os.path.join(OUT, "noisejacpen_official_test.json"), encoding="utf-8"))["noise_jacpen"]
out["NCSR"] = {s: {"test_acc": nj[s]["test_acc"], "k1": nj[s]["k1"]} for s in map(str, SEEDS)}

json.dump(out, open(os.path.join(OUT, "five_seed_official_test.json"), "w", encoding="utf-8"), indent=1)
for arm in ("baseline", "jacpen001", "NCSR", "classical"):
    print(arm, "clean %.3f k1 %.3f" % (np.mean([out[arm][str(s)]["test_acc"] for s in SEEDS]),
                                        np.mean([out[arm][str(s)]["k1"] for s in SEEDS])))
print("done")
