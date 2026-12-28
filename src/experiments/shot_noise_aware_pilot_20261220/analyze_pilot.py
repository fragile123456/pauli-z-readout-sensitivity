# -*- coding: utf-8 -*-
import json, os, sys
import numpy as np
sys.stdout.reconfigure(encoding='utf-8')
D = os.path.dirname(os.path.abspath(__file__))
rows = {}
for s in (1781, 1782, 1783):
    fn = "results.json" if s == 1781 else f"results_{s}.json"
    rows[s] = json.load(open(os.path.join(D, fn), encoding="utf-8"))

print("exact-feature accuracy by seed:")
for s in (1781, 1782, 1783):
    a = rows[s]["arms"]["exact"]["exact_acc"]
    b = rows[s]["arms"]["shotaware"]["exact_acc"]
    print(f"  seed {s}: exact {a:.3f}  shotaware {b:.3f}  delta {b-a:+.3f}")
print()
print("shot-level delta (shotaware - exact), pp:")
for S in ["16", "32", "64", "128", "256", "512", "1024"]:
    ds = []
    for s in (1781, 1782, 1783):
        a = rows[s]["arms"]["exact"]["shots"][S]["acc"]
        b = rows[s]["arms"]["shotaware"]["shots"][S]["acc"]
        ds.append(b - a)
    print(f"  S={int(S):>4}: mean {np.mean(ds):+.3f}   seeds " + " ".join(f"{x:+.3f}" for x in ds))
