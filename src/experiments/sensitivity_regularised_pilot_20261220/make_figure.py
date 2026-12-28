# -*- coding: utf-8 -*-
"""Figure for the sensitivity-regularisation revision (3 panels)."""
import os, sys, json
sys.path.insert(0, os.path.join(os.environ['TEMP'], 'lo_render', 'pylib'))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = os.path.dirname(os.path.abspath(__file__))
SENS = os.path.join(os.path.dirname(D), "readout_sensitivity_20261220")
te = json.load(open(os.path.join(D, "test_eval.json"), encoding="utf-8"))
se = json.load(open(os.path.join(SENS, "results.json"), encoding="utf-8"))
cf = json.load(open(os.path.join(D, "confirm_results.json"), encoding="utf-8"))
S = ("1781", "1782", "1783")

fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.0))

# --- (a) Jacobian median by arm/seed ---
jq = np.array([se["seeds"][s]["jac_quantum_median"] for s in S])
jc = np.array([se["seeds"][s]["jac_classical_median"] for s in S])
jr = np.array([cf["jacpen001"][s]["jac_median"] for s in S])
x = np.arange(3); w = 0.26
ax[0].bar(x - w, jq, w, label="Quantum (baseline)", color="#d95f02")
ax[0].bar(x, jc, w, label="Classical matched", color="#1b9e77")
ax[0].bar(x + w, jr, w, label="Quantum, Jacobian penalty", color="#7570b3")
ax[0].set_yscale("log")
ax[0].set_xticks(x); ax[0].set_xticklabels([f"seed {s}" for s in S])
ax[0].set_ylabel("median ||d f / d x||$_F$")
ax[0].set_title("(a) Input sensitivity of the readout")
ax[0].set_ylim(0.22, 25)
ax[0].legend(fontsize=6.8, loc="upper right", frameon=False, ncol=1)

# --- (b) corruption curves on official test ---
ks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
def curves(arm):
    out = []
    for k in ks:
        if k == 0.0:
            v = [te[arm][s]["test_acc"] for s in S]
        else:
            v = [te[arm][s]["corrupt"][str(k)] for s in S]
        out.append(np.array(v))
    return np.array(out)

cb = curves("baseline"); cr = curves("jacpen001")
ax[1].plot(ks, cb.mean(1), "-o", color="#d95f02", label="Quantum (baseline)")
ax[1].fill_between(ks, cb.min(1), cb.max(1), color="#d95f02", alpha=0.15)
ax[1].plot(ks, cr.mean(1), "-s", color="#7570b3", label="Quantum, Jacobian penalty")
ax[1].fill_between(ks, cr.min(1), cr.max(1), color="#7570b3", alpha=0.15)
ax[1].set_xlabel("Corruption level k  ($\\sigma$ = k $\\times$ 0.291)")
ax[1].set_ylabel("Official-test accuracy (%)")
ax[1].set_title("(b) Robustness restored by the penalty")
ax[1].legend(fontsize=7.5, frameon=False, loc="lower left")
ax[1].set_ylim(58, 92)

# --- (c) per-seed clean and k=1.0 ---
bb = np.array([te["baseline"][s]["test_acc"] for s in S])
br = np.array([te["jacpen001"][s]["test_acc"] for s in S])
bk = np.array([te["baseline"][s]["corrupt"]["1.0"] for s in S])
rk = np.array([te["jacpen001"][s]["corrupt"]["1.0"] for s in S])
xp = np.arange(3)
ax[2].scatter(xp - 0.08, bb, color="#d95f02", marker="o", label="baseline, clean")
ax[2].scatter(xp + 0.08, br, color="#7570b3", marker="o", label="penalised, clean")
ax[2].scatter(xp - 0.08, bk, color="#d95f02", marker="v", label="baseline, k=1.0")
ax[2].scatter(xp + 0.08, rk, color="#7570b3", marker="v", label="penalised, k=1.0")
for i in range(3):
    ax[2].annotate(f"{bk[i]:.0f}", (xp[i] - 0.08, bk[i] - 1.2), fontsize=7, color="#d95f02", ha="center")
    ax[2].annotate(f"{rk[i]:.0f}", (xp[i] + 0.08, rk[i] - 1.2), fontsize=7, color="#7570b3", ha="center")
ax[2].set_xticks(xp); ax[2].set_xticklabels([f"seed {s}" for s in S])
ax[2].set_ylabel("Official-test accuracy (%)")
ax[2].set_title("(c) Per-seed, clean and corrupted")
ax[2].set_ylim(52, 92)
ax[2].legend(fontsize=6.2, frameon=False, loc="lower center", ncol=2)

plt.tight_layout()
out1 = os.path.join(D, "fig_sensitivity.png")
out2 = os.path.join(D, "fig_sensitivity.pdf")
plt.savefig(out1, dpi=200); plt.savefig(out2)
print("saved", out1, out2)
