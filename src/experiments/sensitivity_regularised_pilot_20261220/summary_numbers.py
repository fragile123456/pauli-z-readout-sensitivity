# -*- coding: utf-8 -*-
"""Collect the headline numbers for the sensitivity-regularisation revision."""
import json, os, sys
import numpy as np
sys.stdout.reconfigure(encoding='utf-8')
D = os.path.dirname(os.path.abspath(__file__))
SENS = os.path.join(os.path.dirname(D), "readout_sensitivity_20261220")
PILOT = os.path.join(os.path.dirname(D), "shot_noise_aware_pilot_20261220")

te = json.load(open(os.path.join(D, "test_eval.json"), encoding="utf-8"))
ci = json.load(open(os.path.join(D, "bootstrap_ci.json"), encoding="utf-8"))
sb = json.load(open(os.path.join(D, "shot_budget_eval.json"), encoding="utf-8"))
se = json.load(open(os.path.join(SENS, "results.json"), encoding="utf-8"))
cf = json.load(open(os.path.join(D, "confirm_results.json"), encoding="utf-8"))

S = ("1781", "1782", "1783")
print("== Jacobian median (val, 1024 samples, view 0) ==")
for s in S:
    q = se["seeds"][s]["jac_quantum_median"]; c = se["seeds"][s]["jac_classical_median"]
    print(f"  {s}: quantum {q:.3f} classical {c:.3f} ratio {q/c:.2f}x | jacpen001 {cf['jacpen001'][s]['jac_median']:.3f}")

def arr(d, arm, key):
    return np.array([d[arm][s][key] for s in S])

print("\n== official test clean ==")
b = arr(te, "baseline", "test_acc"); r = arr(te, "jacpen001", "test_acc")
print(" baseline", b.round(3), "mean", b.mean().round(3))
print(" jacpen001", r.round(3), "mean", r.mean().round(3), "delta", (r.mean()-b.mean()).round(3))

for k in ("0.2", "0.4", "0.6", "0.8", "1.0"):
    b = np.array([te["baseline"][s]["corrupt"][k] for s in S])
    r = np.array([te["jacpen001"][s]["corrupt"][k] for s in S])
    print(f" k={k}: baseline {b.mean():.3f} jacpen001 {r.mean():.3f} delta {r.mean()-b.mean():+.3f}")

print("\n== bootstrap CI ==")
for tag in ("clean", "k1"):
    for s in S:
        print(f"  {tag} {s}: {ci[tag][s]['delta_pp']:+.3f}  CI {ci[tag][s]['ci95'][0]:+.2f}..{ci[tag][s]['ci95'][1]:+.2f}")

print("\n== shot budget (test) ==")
for sh in ("16", "64", "256", "1024"):
    b = np.array([sb["baseline"][s][sh] for s in S]).mean()
    r = np.array([sb["jacpen001"][s][sh] for s in S]).mean()
    print(f"  S={sh}: baseline {b:.3f} jacpen001 {r:.3f} delta {r-b:+.3f}")
