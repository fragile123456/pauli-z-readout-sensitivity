#!/usr/bin/env python3
"""Recompute the reported five-seed comparisons from the recorded per-seed JSON.

Requires only NumPy.  Run from the repository root:
    python scripts/verify_reported_results.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SEEDS = ["1781", "1782", "1783", "1784", "1785"]


def table12() -> dict:
    five = json.loads((RESULTS / "five_seed_official_test.json").read_text(encoding="utf-8"))
    classical = json.loads((RESULTS / "classical_regularized_5seed.json").read_text(encoding="utf-8"))
    arms = [
        ("Quantum, unpenalised", five, "baseline"),
        ("Quantum + SR-PZ (lambda = 0.001)", five, "jacpen001"),
        ("Quantum + NCSR", five, "NCSR"),
        ("Classical polynomial", five, "classical"),
        ("Classical + Jacobian (lambda = 0.004)", classical, "classical_jacpen004"),
        ("Classical + noise (sigma = 0.291)", classical, "classical_noise"),
    ]
    expected = {
        "Quantum, unpenalised": (88.42, 65.68),
        "Quantum + SR-PZ (lambda = 0.001)": (87.84, 78.76),
        "Quantum + NCSR": (88.16, 87.07),
        "Classical polynomial": (88.76, 85.70),
        "Classical + Jacobian (lambda = 0.004)": (87.92, 86.56),
        "Classical + noise (sigma = 0.291)": (84.59, 85.10),
    }
    out = {}
    print("Table 12 — five-seed official-test means (seeds 1781–1785)")
    print(f"{'Arm':44s} {'Clean (%)':>10s} {'k=1.0 (%)':>10s}")
    for label, source, key in arms:
        clean = float(np.mean([source[key][s]["test_acc"] for s in SEEDS]))
        k1 = float(np.mean([source[key][s]["k1"] for s in SEEDS]))
        out[label] = (clean, k1)
        print(f"{label:44s} {clean:10.2f} {k1:10.2f}")
        assert round(clean, 2) == expected[label][0] and round(k1, 2) == expected[label][1]
    return out


def paired_bootstrap() -> None:
    five = json.loads((RESULTS / "five_seed_official_test.json").read_text(encoding="utf-8"))
    classical = json.loads((RESULTS / "classical_regularized_5seed.json").read_text(encoding="utf-8"))
    sources = {"jacpen001": five["jacpen001"], "baseline": five["baseline"],
               "NCSR": five["NCSR"], "classical": five["classical"],
               "classical_jacpen004": classical["classical_jacpen004"]}

    def values(arm: str, metric: str) -> np.ndarray:
        return np.array([sources[arm][s][metric] for s in SEEDS], dtype=float)

    rng = np.random.default_rng(20261228)
    index = rng.integers(0, 5, size=(200_000, 5))
    print("\nPaired seed bootstrap (200,000 resamples; 95% percentile intervals)")
    for a, b in [("NCSR", "classical_jacpen004"), ("NCSR", "classical"), ("jacpen001", "baseline")]:
        for metric, label in [("test_acc", "clean"), ("k1", "k=1.0")]:
            d = values(a, metric) - values(b, metric)
            bs = d[index].mean(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            print(f"  {a} - {b:21s} {label:6s}: {d.mean():+6.2f} pp  [{lo:+.2f}, {hi:+.2f}]")
    print("Intervals containing 0 do not establish a difference at this seed count.")

    print("\nSame-penalty difference in gains: (SR-PZ - baseline) - (classical+Jacobian - classical)")
    for metric, label in [("test_acc", "clean"), ("k1", "k=1.0")]:
        qgain = values("jacpen001", metric) - values("baseline", metric)
        cgain = values("classical_jacpen004", metric) - values("classical", metric)
        d = qgain - cgain
        bs = d[index].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"  {label:6s}: {d.mean():+6.2f} pp  [{lo:+.2f}, {hi:+.2f}]")
    print("Per-seed k=1.0 difference in gains:",
          [round(float(x), 2) for x in
           (values("jacpen001", "k1") - values("baseline", "k1")) -
           (values("classical_jacpen004", "k1") - values("classical", "k1"))])


if __name__ == "__main__":
    table12()
    paired_bootstrap()
