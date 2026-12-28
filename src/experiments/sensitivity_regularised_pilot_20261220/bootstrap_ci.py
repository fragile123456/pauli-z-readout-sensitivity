# -*- coding: utf-8 -*-
"""Paired group-bootstrap CIs for the main claims on the official test set.

Claims:
  (a) clean: jacpen001 - baseline accuracy (3 seeds)
  (b) corruption k=1.0: jacpen001 - baseline accuracy
  (c) group-level uncertainty: resample 282-type filename-prefix groups (4000 draws)
"""
import os, sys, json
sys.path.insert(0, os.path.join(os.environ['TEMP'], 'lo_render', 'pylib'))
import numpy as np
import torch

ROOT = r"H:\工程模型算法开发\量子编程\Yeast_QMI_Reproducibility_Package"
T = os.path.join(ROOT, "official_test_readout_20261206")
OUT = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.join(os.path.dirname(OUT), "shot_noise_aware_pilot_20261220")
sys.path.insert(0, ROOT)
from qmi_followup import Circuit

torch.set_num_threads(8)
SEEDS = (1781, 1782, 1783)

test = torch.from_numpy(np.load(os.path.join(T, "test_features.npy"))).float()
with np.load(os.path.join(T, "predictions.npz"), allow_pickle=False) as d:
    y = d["labels"]; groups = d["groups"]


@torch.inference_mode()
def preds(m, x):
    logits = torch.cat([m.readout(m.quantum_features(x[i:i + 512].flatten(0, 1))).view(-1, 4, 12).mean(1)
                        for i in range(0, len(x), 512)])
    return logits.argmax(1).numpy()


def boot(y, pa, pb, groups, n=4000, seed=1):
    """paired group bootstrap of accuracy(b) - accuracy(a), in pp"""
    codes = np.unique(groups, return_inverse=True)[1]
    ng = codes.max() + 1
    ca = (pa == y).astype(float); cb = (pb == y).astype(float)
    sa = np.bincount(codes, weights=ca, minlength=ng); sb = np.bincount(codes, weights=cb, minlength=ng)
    sz = np.bincount(codes, minlength=ng)
    rng = np.random.default_rng(seed)
    draws = rng.integers(ng, size=(n, ng))
    da = sa[draws].sum(1) / sz[draws].sum(1)
    db = sb[draws].sum(1) / sz[draws].sum(1)
    d = 100 * (db - da)
    return {"delta_pp": float(100 * (cb.mean() - ca.mean())),
            "ci95": [float(np.quantile(d, .025)), float(np.quantile(d, .975))],
            "p_boot_le_zero": float((d <= 0).mean())}

res = {"clean": {}, "k1": {}}
PRED_DIR = os.path.join(OUT, "test_predictions")
os.makedirs(PRED_DIR, exist_ok=True)

for s in SEEDS:
    mb = Circuit(4, 2, "ring", 4)
    mb.load_state_dict(torch.load(os.path.join(PILOT, f"circuit_exact_{s}.pt"), weights_only=True))
    mr = Circuit(4, 2, "ring", 4)
    mr.load_state_dict(torch.load(os.path.join(OUT, f"confirm_jacpen001_{s}.pt"), weights_only=True))

    pb_clean = preds(mb, test); pr_clean = preds(mr, test)
    g = torch.Generator().manual_seed(9000 + s)
    xn = test + torch.randn(test.shape, generator=g) * 0.291
    pb_k1 = preds(mb, xn); pr_k1 = preds(mr, xn)

    res["clean"][str(s)] = boot(y, pb_clean, pr_clean, groups)
    res["k1"][str(s)] = boot(y, pb_k1, pr_k1, groups)
    np.savez(os.path.join(PRED_DIR, f"preds_{s}.npz"), pb_clean=pb_clean, pr_clean=pr_clean,
             pb_k1=pb_k1, pr_k1=pr_k1, y=y, groups=groups)
    print(s, "clean", res["clean"][str(s)])
    print(s, "k1   ", res["k1"][str(s)])

# seed-averaged claims: pool the three seeds (same test images -> average the per-seed correct arrays)
with open(os.path.join(OUT, "bootstrap_ci.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved bootstrap_ci.json")
