# Input sensitivity of a four-qubit quantum measurement layer

Code and recorded results accompanying the manuscript

**Input sensitivity of a four-qubit quantum measurement layer: diagnosis and regularisation of Pauli-Z correlator readouts**

The study compares a four-qubit Pauli-Z correlator readout with a parameter-matched classical polynomial head, diagnoses the readout's large input sensitivity by the median input Jacobian, and evaluates a Jacobian-based training penalty (SR-PZ) and its noise-coupled extension (NCSR). This repository contains the analysis code, recorded per-seed results, and final figure files. It does **not** redistribute the DeepYeast images, their derived feature tensors, or the upstream encoder weights; see [data/README.md](data/README.md) and [DATA_RIGHTS.md](DATA_RIGHTS.md).

## Quick check (no data download)

The fastest way to verify the central five-seed comparison needs only NumPy:

```bash
python -m pip install numpy
python scripts/verify_reported_results.py
```

This reads `results/five_seed_official_test.json` and `results/classical_regularized_5seed.json`, prints the six-arm Table 12, and recomputes the 200,000-resample paired seed bootstrap reported in Section 3.6.

## Repository layout

```text
.
├── README.md
├── LICENSE                       # MIT for original project code
├── DATA_RIGHTS.md                # data / third-party asset notice
├── THIRD_PARTY_NOTICES.md
├── CITATION.cff
├── requirements.txt
├── data/README.md                # external data: names, sizes, SHA256, provenance
├── results/                      # small JSON records used in the manuscript
│   ├── five_seed_official_test.json
│   ├── classical_regularized_5seed.json
│   ├── five_seed_paired_bootstrap.json
│   └── ...
├── scripts/verify_reported_results.py
├── src/core/                     # readout model definition and test-readout utilities
│   ├── qmi_followup.py
│   ├── quantum_contribution_screen.py
│   └── official_test_readout_20261206.py
├── src/experiments/
│   ├── readout_sensitivity_20261220/
│   ├── shot_noise_aware_pilot_20261220/
│   └── sensitivity_regularised_pilot_20261220/
│       └── revision_5seed/        # five-seed and classical-control scripts
└── figures/                       # final paper figures (PDF, SVG, EPS, PNG where available)
```

## Environment

The captured run used Python 3.11.9, PyTorch 2.5.1+cu121, NumPy 1.26.4, Pillow 12.2.0, h5py 3.16.0 and Matplotlib 3.11.1.

```bash
python -m pip install -r requirements.txt
```

The verification script alone only needs NumPy.

## What is included

- `src/core/`: NumPy/PyTorch definitions of the Pauli-Z correlator circuit, its classical polynomial control and the official-test utilities.
- `src/experiments/`: the experiment and analysis scripts, small readout checkpoints, and recorded JSON outputs from the internal run. `revision_5seed/` contains the scripts that evaluated all six arms on seeds 1781–1785, including the classical Jacobian and noise-augmentation controls.
- `results/`: the result files behind Table 12 and the reported seed-bootstrap intervals.
- `figures/`: the final production files of the manuscript figures.

## Reproducing from the feature caches

The full analysis starts from frozen 384-dimensional image features. These caches are large and not redistributed here. `data/README.md` lists the required filenames, byte sizes and SHA256 checksums; the public DeepYeast dataset is at <https://github.com/tanelp/deepyeast>.

The archived experiment scripts keep the original `ROOT` and `PACK` constants from the authors' workstation. To rerun on another machine, set those constants at the top of the script to your local data tree (the original layout kept `quantum_contribution_screen_v2/` and `official_test_readout_20261206/` below that root). The scripts are the exact analysis code used for the reported results; they are an archival snapshot rather than a single-command pipeline.

Useful starting points:

- `src/experiments/readout_sensitivity_20261220/sensitivity_pilot.py` — matched classical-head training, Jacobian estimate, and corruption probe.
- `src/experiments/sensitivity_regularised_pilot_20261220/test_eval.py` — three-seed held-out evaluation after readout refitting.
- `src/experiments/sensitivity_regularised_pilot_20261220/noisejacpen_official_test.py` — five-seed NCSR official-test evaluation.
- `src/experiments/sensitivity_regularised_pilot_20261220/revision_5seed/five_seed_fill_20261228.py` — five-seed assembly of baseline, SR-PZ, NCSR and classical results.
- `src/experiments/sensitivity_regularised_pilot_20261220/revision_5seed/classical_regularized_baseline_5seed.py` — classical + Jacobian and classical + noise controls.

## Reported comparison

Five seeds (1781–1785), official test set, mean accuracy (%):

| Arm | Clean | k = 1.0 |
|---|---:|---:|
| Quantum, unpenalised | 88.42 | 65.68 |
| Quantum + SR-PZ (λ = 0.001) | 87.84 | 78.76 |
| Quantum + NCSR | 88.16 | 87.07 |
| Classical polynomial | 88.76 | 85.70 |
| Classical + Jacobian (λ = 0.004) | 87.92 | 86.56 |
| Classical + noise (σ = 0.291) | 84.59 | 85.10 |

Paired seed-bootstrap 95% intervals (200,000 resamples): NCSR − classical+Jacobian is +0.24 points clean [−1.83, 2.29] and +0.51 points at k = 1.0 [−3.39, 3.16]; SR-PZ − baseline is +13.07 points at k = 1.0 [7.76, 17.41]. Intervals containing zero are reported as such and are not claims of a difference.

The same penalty has a much larger gain on the quantum head than on the classical control: +13.07 points at k = 1.0 versus +0.86 points. The difference in gains is +12.21 points (95% seed-bootstrap interval 6.49 to 17.57), positive in all five seeds. The clean-accuracy difference in gains is +0.26 points [−2.11, 2.67] and is not resolved. This is a differential response to the same training intervention, not an overall accuracy advantage over the classical controls.

## Data, weights and licensing

Original project code is released under the MIT License (`LICENSE`). The DeepYeast dataset, its derived feature arrays, and upstream encoder weights are not included and remain subject to their upstream terms; see `DATA_RIGHTS.md` and `THIRD_PARTY_NOTICES.md`. The small readout checkpoints under `src/experiments/` are original project artefacts retained as experimental records.

## Citation

Please cite the manuscript (and this repository once its GitHub URL is available). See `CITATION.cff`.

Corresponding authors: Xiaochun Chen (chen.xc@163.com) and Cong Guo (cguo@spinq.com).
