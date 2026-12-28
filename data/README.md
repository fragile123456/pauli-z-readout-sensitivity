# External data required for a full rerun

This repository does not redistribute the DeepYeast images, their derived feature arrays, or the upstream encoder weights.

## Public benchmark

- DeepYeast: <https://github.com/tanelp/deepyeast>
- The manuscript uses the official 12-class split: 65,000 training crops, 12,500 validation crops and 12,500 test crops.
- Please follow the upstream repository for image download, split lists and reference weights.

## Processed feature caches used by the readout experiments

Place these files at the paths below (relative to `src/core/`) before rerunning the archived scripts:

| File | Bytes | SHA256 |
|---|---:|---|
| `quantum_contribution_screen_v2/train_features.npy` | 199,680,128 | `a4429fbedacabced49dbca4d73a9dc408990672da21a54737d8f91b49468d554` |
| `quantum_contribution_screen_v2/val_features.npy` | 38,400,128 | `69a2202bafe57d08dafba72692f947688feb20dddd31fe98a1e5107f00217ee5` |
| `official_test_readout_20261206/test_features.npy` | 38,400,128 | `a9a58f3f2ab4925cd5d7256ea23b9c05eb4c528ff81870fcd452034ffbcb801a` |

These are the three large feature caches used in the five-seed comparison. The full processed arrays and the internal reproducibility package are available from the corresponding author. They are not committed because of their size and because the upstream dataset/weight redistribution terms were not explicit in the inspected copies.

## What the caches contain

- `train_features.npy`: frozen 384-dimensional visual features for training crops across the four listed views.
- `val_features.npy`: frozen validation features (four views).
- `test_features.npy`: frozen official-test features (four views).

Feature arrays are float32 NumPy arrays. The exact row counts and view ordering are recorded in the original experiment scripts. Do not regenerate them with a different encoder checkpoint if you intend to reproduce the published numbers exactly.
