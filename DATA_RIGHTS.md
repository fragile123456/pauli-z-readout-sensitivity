# Data and third-party asset notice

## Dataset

- Dataset: DeepYeast, 12-class budding-yeast protein localization microscopy benchmark.
- Upstream repository: <https://github.com/tanelp/deepyeast>
- Upstream data overview: <https://kodu.ut.ee/~leopoldp/2016_DeepYeast/reports/data_overview.html>
- Original study: Pärnamaa T, Parts L. Accurate classification of protein subcellular localization from high-throughput microscopy images using deep learning. G3. 2017;7(5):1385–1392.
- Underlying microscopy data: Chong YT et al. Yeast proteome dynamics from single cell imaging and automated analysis. Cell. 2015;161(6):1413–1424.

This repository does **not** include the DeepYeast image archive, processed feature arrays, or pretrained encoder weights. The upstream DeepYeast code is stated as MIT by its repository; the dataset download page/archive did not carry a separate redistribution licence notice in the inspected copy. Public availability is not treated here as proof of a data licence. Confirm the upstream terms before redistributing any data or weights.

## Included code and small checkpoints

`LICENSE` (MIT) covers the original project source code in this repository. The small readout-head checkpoints under `src/experiments/` are original project artefacts included as experimental records. Third-party datasets, weights, figures and published materials are excluded from the MIT notice.

## Reuse

For review/reproduction, readers should obtain DeepYeast and the upstream encoder weights from their official sources, then follow `data/README.md` to place the derived feature caches.
