# -*- coding: utf-8 -*-
"""PIFiA external cohort: do the jacpen001 heads survive transfer to an independent acquisition?

Zero-shot: heads trained on DeepYeast frozen features, applied to the PIFiA features
(341,089 crops, 110 proteins, 12 classes), aggregated per ORF by mean softmax and argmax.
Compare archived baseline heads (z15_ring_*)  with jacpen001 heads, 3 seeds.
"""
import os, sys, json, time
sys.path.insert(0, os.path.join(os.environ['TEMP'], 'lo_render', 'pylib'))
import numpy as np
import torch

OUT = os.path.dirname(os.path.abspath(__file__))
PACK = r"H:\工程模型算法开发\量子编程\Yeast_QMI_Reproducibility_Package"
PIF = os.path.join(os.path.dirname(PACK), "public_protein_imaging", "external_adaptation", "pifia_external")
EXP = r"C:\Users\Administrator\Desktop\量子投稿\实验\QST_PIFIA_external_readout_20261213"
sys.path.insert(0, PACK)
from qmi_followup import Circuit

torch.set_num_threads(8)
SEEDS = (1781, 1782, 1783)

feat = np.load(os.path.join(EXP, "pifia_features.npy"), mmap_mode="r")
pred = np.load(os.path.join(EXP, "predictions.npz"), allow_pickle=False)
orfs = pred["orfs"]; y = pred["y"]
crop_orfs = np.load(os.path.join(PIF, "pifia_crops.npz"), allow_pickle=False)["orfs"]
orf_to_index = {o: i for i, o in enumerate(orfs)}
crop_idx = np.asarray([orf_to_index[o] for o in crop_orfs], dtype=np.int64)
counts = np.bincount(crop_idx, minlength=len(orfs))
print("crops", len(crop_idx), "orfs", len(orfs), "counts min/max", counts.min(), counts.max())


@torch.inference_mode()
def orf_probs(model):
    agg = np.zeros((len(orfs), 12), dtype=np.float64)
    B = 8192
    for start in range(0, len(feat), B):
        xb = torch.from_numpy(np.array(feat[start:start + B])).float()
        logits = model.readout(model.quantum_features(xb.flatten(0, 1))).view(len(xb), 4, 12).mean(1)
        p = logits.softmax(1).numpy()
        np.add.at(agg, crop_idx[start:start + B], p)
    return agg / counts[:, None]


def score(preds):
    rec = [float(np.mean(preds[y == c] == c)) for c in range(12)]
    return {"top1": float(100 * np.mean(preds == y)),
            "macro_recall": float(100 * np.mean(rec))}


out = {}
for s in SEEDS:
    t = time.time()
    mb = Circuit(4, 2, "ring", 4)
    mb.load_state_dict(torch.load(os.path.join(PACK, "official_test_readout_20261206", f"z15_ring_{s}.pt"), weights_only=True))
    mj = Circuit(4, 2, "ring", 4)
    mj.load_state_dict(torch.load(os.path.join(OUT, f"confirm_jacpen001_{s}.pt"), weights_only=True))
    rb = score(orf_probs(mb).argmax(1))
    rj = score(orf_probs(mj).argmax(1))
    out[str(s)] = {"baseline": rb, "jacpen001": rj}
    print(s, "baseline", rb, "jacpen", rj, f"({time.time()-t:.0f}s)", flush=True)

with open(os.path.join(OUT, "pifia_penalty_eval.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print("saved pifia_penalty_eval.json")
