# -*- coding: utf-8 -*-
"""Shot-budget evaluation of baseline vs jacpen001 quantum readout on the official test set.

Uses QuantumCorrelator.forward_shots (multinomial sampling of the 16-outcome distribution).
3 seeds x 2 arms x 7 shot budgets x 3 sampling repeats.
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
SHOTS = [16, 32, 64, 128, 256, 512, 1024]

test = torch.from_numpy(np.load(os.path.join(T, "test_features.npy"))).float()
with np.load(os.path.join(T, "predictions.npz"), allow_pickle=False) as d:
    y = d["labels"]


@torch.inference_mode()
def acc_shots(m, S, gen):
    xs = test.flatten(0, 1).float()
    out = []
    for i in range(0, len(xs), 2048):
        xb = xs[i:i + 2048]
        out.append(m.forward_shots(xb, S, gen))
    logits = torch.cat(out).view(-1, 4, 12).mean(1)
    return float(100 * (logits.argmax(1).numpy() == y).mean())


out = {"baseline": {}, "jacpen001": {}}
for s in SEEDS:
    mb = Circuit(4, 2, "ring", 4)
    mb.load_state_dict(torch.load(os.path.join(PILOT, f"circuit_exact_{s}.pt"), weights_only=True))
    mr = Circuit(4, 2, "ring", 4)
    mr.load_state_dict(torch.load(os.path.join(OUT, f"confirm_jacpen001_{s}.pt"), weights_only=True))
    for name, m in (("baseline", mb), ("jacpen001", mr)):
        out[name][str(s)] = {}
        for S in SHOTS:
            vals = []
            for rep in range(3):
                gen = torch.Generator().manual_seed(s * 100 + S + rep * 7919)
                vals.append(acc_shots(m, S, gen))
            out[name][str(s)][str(S)] = float(np.mean(vals))
        print(name, s, {k: round(v, 2) for k, v in out[name][str(s)].items()}, flush=True)
    with open(os.path.join(OUT, "shot_budget_eval.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
print("saved shot_budget_eval.json")
