# Reported numeric checks

`scripts/verify_reported_results.py` reproduces the two headline numerical displays of the five-seed comparison from JSON records in `results/`.

## Table 12 — five-seed official-test accuracy

| Arm | Clean (%) | k = 1.0 (%) |
|---|---:|---:|
| Quantum, unpenalised | 88.42 | 65.68 |
| Quantum + SR-PZ (lambda = 0.001) | 87.84 | 78.76 |
| Quantum + NCSR | 88.16 | 87.07 |
| Classical polynomial | 88.76 | 85.70 |
| Classical + Jacobian (lambda = 0.004) | 87.92 | 86.56 |
| Classical + noise (sigma = 0.291) | 84.59 | 85.10 |

Source: `results/five_seed_official_test.json` (baseline, jacpen001, NCSR, classical) and `results/classical_regularized_5seed.json` (the two regularised classical controls). Seeds 1781–1785.

## Paired seed bootstrap

200,000 resamples of the five seed pairs, NumPy generator seed 20261228, percentile intervals. Recorded in `results/five_seed_paired_bootstrap.json`.

| Contrast | Clean difference (pp) | 95% interval | k = 1.0 difference (pp) | 95% interval |
|---|---:|---:|---:|---:|
| NCSR − classical + Jacobian | +0.24 | [−1.83, 2.29] | +0.51 | [−3.39, 3.16] |
| NCSR − classical | −0.60 | [−2.22, 0.77] | +1.37 | [−3.12, 5.04] |
| SR-PZ − baseline | −0.58 | [−2.23, 0.52] | +13.07 | [7.76, 17.41] |

Intervals containing zero are not interpreted as a difference. With five seeds these intervals are descriptive and are not a substitute for an independent replication.

## Difference in gains from the same Jacobian penalty

The seed-level gain at k = 1.0 is 13.07 points for SR-PZ (jacpen001 − baseline) and 0.86 points for the classical control (classical + Jacobian − classical). Their paired difference is 12.21 points with a seed-bootstrap 95% interval of 6.49 to 17.57; the five per-seed differences are 10.43, 19.10, 19.13, 0.97 and 11.41 points, all positive. The corresponding clean-accuracy difference in gains is 0.26 points (95% interval −2.11 to 2.67) and is not resolved. Recorded in `results/five_seed_paired_bootstrap.json` under `difference_in_gains`.
