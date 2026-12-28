# -*- coding: utf-8 -*-
"""Pilot: does shot-noise-aware training improve a 4-qubit Pauli-Z readout head at low shots?

Arms (identical 1,748-parameter Circuit(4,2,'ring',4), identical 8-epoch schedule, seed 1781):
  exact      : trained on exact statevector correlators (the reference protocol)
  shotaware  : trained with multinomial shot noise injected into the correlator features
               (straight-through: forward uses sampled features, gradient uses exact ones)

Evaluation: validation split (12,500 crops, 4 views each), argmax of the 4-view mean logit,
at exact features and at S = 16, 32, 64, 128, 256, 512, 1024 shots.
"""
import sys, os, json, time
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
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1781
EPOCHS = 8
BATCH = 1024

t0 = time.time()
train = torch.from_numpy(np.load(os.path.join(CACHE, "train_features.npy"))).float()
val = torch.from_numpy(np.load(os.path.join(CACHE, "val_features.npy"))).float()
with np.load(os.path.join(ROOT, "train.npz"), allow_pickle=False) as d:
    labels = torch.as_tensor(d["y"], dtype=torch.long)
with np.load(os.path.join(ROOT, "val.npz"), allow_pickle=False) as d:
    y = d["y"]; groups = d["groups"]
print("train", tuple(train.shape), "val", tuple(val.shape), "load %.1fs" % (time.time() - t0))


def sampled_features(model, xb, S, gen):
    """exact statevector, then multinomial S-shot estimate of the 15 correlators"""
    state = model.statevector(xb)
    probs = state.abs().square().clamp_min(0)
    probs = probs / probs.sum(1, keepdim=True).clamp_min(1e-12)
    draws = torch.multinomial(probs, S, replacement=True, generator=gen)
    return model.observables[draws].mean(1).to(xb.dtype)


def train_arm(arm):
    torch.manual_seed(SEED)
    model = Circuit(4, 2, "ring", 4)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.0001)
    gen = torch.Generator().manual_seed(SEED)
    for epoch in range(EPOCHS):
        perm = torch.randperm(len(train), generator=gen)
        tot = 0.0; nb = 0
        for idx in perm.split(BATCH):
            views = torch.randint(4, (len(idx),), generator=gen)
            xb = train[idx, views].float()
            if arm == "exact":
                logits = model(xb)
            else:
                # mixed shot budgets: draw S per batch from a log-uniform-ish set
                S = int(np.random.default_rng(SEED * 100 + epoch * 64 + nb).choice(
                    [32, 64, 128, 256]))
                ex = model.quantum_features(xb)
                sm = sampled_features(model, xb, S, gen)
                feats = ex + (sm - ex).detach()
                logits = model.readout(feats)
            loss = F.cross_entropy(logits, labels[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward(); opt.step()
            tot += float(loss); nb += 1
        print(f"{arm} epoch {epoch+1} loss {tot/nb:.4f}", flush=True)
    return model


@torch.inference_mode()
def eval_exact(model):
    logits = torch.cat([model(val[i:i + 512].flatten(0, 1).float()).view(-1, 4, 12).mean(1)
                        for i in range(0, len(val), 512)])
    pred = logits.argmax(1).numpy()
    return float(100 * (pred == y).mean()), pred


@torch.inference_mode()
def eval_shots(model, S, seed, nrep=3):
    xs = val.flatten(0, 1).float()            # (50000, 384)
    accs = []
    preds_last = None
    for rep in range(nrep):
        gen = torch.Generator().manual_seed(seed * 1000 + rep)
        out = []
        for i in range(0, len(xs), 2048):
            xb = xs[i:i + 2048]
            sm = sampled_features(model, xb, S, gen)
            out.append(model.readout(sm))
        logits = torch.cat(out).view(-1, 4, 12).mean(1)
        pred = logits.argmax(1).numpy()
        accs.append(float(100 * (pred == y).mean()))
        preds_last = pred
    return float(np.mean(accs)), float(np.std(accs)), preds_last


results = {"protocol": {"seed": SEED, "epochs": EPOCHS, "batch": BATCH,
                        "shots_eval": [16, 32, 64, 128, 256, 512, 1024],
                        "train_noise_arm": "S per batch drawn from {32,64,128,256}; STE"},
           "arms": {}}

models = {}
for arm in ("exact", "shotaware"):
    ta = time.time()
    models[arm] = train_arm(arm)
    acc, pred = eval_exact(models[arm])
    results["arms"][arm] = {"exact_acc": acc, "train_time_s": round(time.time() - ta, 1)}
    torch.save(models[arm].state_dict(), os.path.join(OUT, f"circuit_{arm}_{SEED}.pt"))
    results["arms"][arm]["exact_pred"] = pred.tolist()
    print(f"[{arm}] exact accuracy {acc:.3f}%  ({time.time()-ta:.0f}s)", flush=True)

for S in [16, 32, 64, 128, 256, 512, 1024]:
    for arm in ("exact", "shotaware"):
        m, sd, pred = eval_shots(models[arm], S, seed=SEED + S)
        results["arms"][arm].setdefault("shots", {})[str(S)] = {"acc": m, "sd": sd}
        print(f"S={S:4d}  {arm:9s}  acc {m:.3f} +/- {sd:.3f}", flush=True)

with open(os.path.join(OUT, f"results_{SEED}.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1)
print("saved", os.path.join(OUT, "results.json"))

