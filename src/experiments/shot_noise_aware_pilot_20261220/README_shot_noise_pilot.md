# Shot-noise-aware readout training — pilot (2026-12-20)

**Question.** Does injecting finite-shot measurement noise during training turn the
4-qubit Pauli-Z correlator readout into a better low-shot classifier than the
standard exact-feature training?

**Answer: no. Dropped as a candidate contribution.**

## Protocol

| | |
|---|---|
| model | `qmi_followup.Circuit(4, 2, "ring", 4)`, 1,748 parameters |
| training data | frozen Md1 features, 65,000 crops x 4 views x 384 |
| schedule | 8 epochs, AdamW lr 0.003, wd 0.0001, batch 1024, one random view per crop per epoch |
| seeds | 1781, 1782, 1783 |
| arms | `exact` (reference protocol) vs `shotaware` |
| shot-aware training | per batch draw S from {32,64,128,256}; multinomial sampling of the 16-outcome statevector distribution; straight-through (forward uses sampled correlators, gradient uses exact ones) |
| evaluation | validation 12,500 crops x 4 views, argmax of the 4-view mean logit; shots 16, 32, 64, 128, 256, 512, 1024, 3 sampling repeats each |
| hardware | CPU, torch 2.15.0 |

## Results (validation accuracy, %)

Exact-feature evaluation:

| seed | exact | shotaware | delta (pp) |
|---|---|---|---|
| 1781 | 88.704 | 89.008 | +0.304 |
| 1782 | 88.624 | 88.400 | -0.224 |
| 1783 | 88.688 | 88.448 | -0.240 |

Grouped bootstrap (282 filename-prefix groups), seed 1781 exact-vs-shotaware:
+0.304 pp, 95% CI -0.166 to +0.890 (includes zero).

Delta (shotaware - exact) by shot budget, mean over the three seeds:

| shots | mean delta (pp) | seeds |
|---|---|---|
| 16 | +0.114 | +0.483, +0.040, -0.181 |
| 32 | +0.012 | +0.360, -0.125, -0.197 |
| 64 | +0.051 | +0.421, -0.043, -0.227 |
| 128 | +0.015 | +0.365, -0.101, -0.219 |
| 256 | -0.035 | +0.312, -0.211, -0.205 |
| 512 | -0.033 | +0.371, -0.232, -0.237 |
| 1024 | -0.015 | +0.349, -0.205, -0.189 |

## Conclusion

The apparent gain on seed 1781 (+0.30 pp exact, +0.48 pp at 16 shots) is seed-specific.
Seed 1781's +0.304 pp delta is not distinguishable from zero (95% CI -0.166 to +0.890).
Pooled mean delta is +0.11 pp at 16 shots and about zero elsewhere.

Shot-noise-aware training is **not** a reliable method contribution for this readout.

## Files

- `pilot.py` — training/evaluation script (seed as argv[1])
- `results.json` (seed 1781), `results_1782.json`, `results_1783.json`
- `circuit_{exact,shotaware}_{1781,1782,1783}.pt` — state dicts
- `pilot*.log` — run logs
- `analyze_pilot.py` — three-seed summary
