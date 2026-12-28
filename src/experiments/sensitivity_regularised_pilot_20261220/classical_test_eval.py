# -*- coding: utf-8 -*-
"""Classical matched head on the official test set: clean and corrupted (same probe as quantum)."""
import os, sys, json
sys.path.insert(0, os.path.join(os.environ['TEMP'], 'lo_render', 'pylib'))
import numpy as np
import torch

ROOT = r"H:\工程模型算法开发\量子编程\Yeast_QMI_Reproducibility_Package"
T = os.path.join(ROOT, "official_test_readout_20261206")
OUT = os.path.dirname(os.path.abspath(__file__))
SENS = os.path.join(os.path.dirname(OUT), "readout_sensitivity_20261220")
sys.path.insert(0, ROOT)
from qmi_followup import ClassicalCorrelator

torch.set_num_threads(8)
SEEDS = (1781, 1782, 1783)
test = torch.from_numpy(np.load(os.path.join(T, "test_features.npy"))).float()
with np.load(os.path.join(T, "predictions.npz"), allow_pickle=False) as d:
    y = d["labels"]


@torch.inference_mode()
def acc(m, x):
    n = 4
    def feat(z):
        u = torch.tanh(m.transform(torch.tanh(m.input_map(z))))
        cols = [u[:, [i for i in range(n) if s & (1 << i)]].prod(1) for s in range(1, 1 << n)]
        return torch.stack(cols, 1)
    logits = torch.cat([m.readout(feat(x[i:i + 512].flatten(0, 1))).view(-1, 4, 12).mean(1)
                        for i in range(0, len(x), 512)])
    return float(100 * (logits.argmax(1).numpy() == y).mean())


out = {}
for s in SEEDS:
    m = ClassicalCorrelator(complete=True)
    m.load_state_dict(torch.load(os.path.join(SENS, f"classical_{s}.pt"), weights_only=True))
    out[str(s)] = {"clean": acc(m, test)}
    for k in (0.4, 0.6, 0.8, 1.0):
        vals = []
        for rep in range(3):
            g = torch.Generator().manual_seed(9000 + s + rep)
            xn = test + torch.randn(test.shape, generator=g) * (k * 0.291)
            vals.append(acc(m, xn))
        out[str(s)][str(k)] = float(np.mean(vals))
    print(s, out[str(s)], flush=True)

with open(os.path.join(OUT, "classical_test_eval.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("saved classical_test_eval.json")
