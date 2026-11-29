# Gradient-Free Few-Shot Φ-OTDR Event Recognition via Dual-View Subspace Modelling

Core implementation accompanying the manuscript of the same title. Version 0.1.0 packages the final **log-STFT + reshape** method, its fixed experimental protocol and reference metrics. Publication status: manuscript in preparation; no publication DOI has been assigned here.

The repository is public. [Download the verified v0.1.0 code as a ZIP](https://github.com/gaoqiqi88888/phi-otdr-dualview-subspace/archive/refs/tags/v0.1.0.zip), or clone this repository. CPU unit tests and reference-table checks run without the private dataset or pretrained weights; full signal inference requires both as described below.

Each 4096-point trace becomes two 168 × 168 images. A shared, externally pretrained **DINOv2-S/14** encoder remains frozen. Class-specific PCA subspaces fit labelled support tokens; raw residual distances combine with 2:1 log-STFT/reshape weights. A separate calibrated reshape-token memory ranks unknown events. There are **zero target neural gradient updates**, but support fitting and labelled validation are still target-data adaptation.

## Scope of this release

- Deterministic views, checkpoint-verified frozen encoding, support fitting and batched inference.
- Fixed six-class dataset identity, train/validation/test checks and all 20 nested support orders.
- Closed-set and five held-out-class evaluation at K = 1, 2, 4, 8 and 16.
- Per-query output files, per-draw metrics, sample-SD summaries and execution receipts.
- CPU unit tests, GitHub Actions and a recorded regression against the original local implementation.

The five-baseline summary is included as an archived reference. Baseline training scripts, full ablation/figure-generation pipelines, manuscript files, private traces, token caches and pretrained weights are **not bundled** in this core release. The repository alone cannot regenerate all paper figures or run private-data experiments without access to the data.

## Installation

Use Python 3.11 or later in an isolated environment. Install a PyTorch/torchvision build suitable for your GPU from [PyTorch](https://pytorch.org/get-started/locally/), then:

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
python tools/verify_results.py
otdr-dualview --help
```

The original validation used Python 3.14.6, PyTorch 2.12.1+cu132 and an NVIDIA RTX 4090. See [the environment record](reference_results/environment.json) and [exact numerical notes](docs/REPRODUCIBILITY.md). CPU mode is useful for functional testing; its arithmetic and runtime are not a reproduction of the CUDA measurements. Dependency lower bounds describe an installation range, not a claim that every combination was tested.

Download the original DINOv2-S/14 checkpoint from the authors:

<https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth>

Place it at `weights/dinov2_vits14_pretrain.pth`. The loader checks SHA-256:

```text
b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9
```

No automatic checkpoint download or remote-code execution is used.

## Data and evaluation

The primary data are not publicly deposited. The manuscript's corresponding author handles access requests. Expected files:

```text
data/
  traces.npy                 # float32, shape (33415, 4096)
  labels.npy                 # class IDs 0..5
  fair_split_indices.npz     # train, validation, test index arrays
```

Class order: car, excavation, manual tapping, road breaker, water, noise. Partitions contain 23,389 / 5,013 / 5,013 records. The supplied configuration resolves paths relative to its own directory. Copy it to `local/data.json` and adjust paths if necessary. Keep private configurations inside the ignored `local/` directory.

```sh
# Cache the two views for all query records and the union of supports.
otdr-dualview extract --config configs/data.example.json --weights weights/dinov2_vits14_pretrain.pth --output cache/paper --device cuda:0

# Quick pipeline check: one support draw, K=16, validation only.
otdr-dualview evaluate --config configs/data.example.json --cache cache/paper --seeds 0 --shots 16 --splits validation --output outputs/smoke --device cuda:0

# Complete core evaluation: 20 draws x 5 K values x 2 partitions.
otdr-dualview evaluate --config configs/data.example.json --cache cache/paper --output outputs/paper --device cuda:0
```

Existing output directories are refused to protect previous runs. Extraction uses batches of 24; cached scoring uses batches of 48. Expect a few GB of disk space for both token caches. Evaluation writes per-query predictions and scores locally; `.gitignore` excludes them.

## Fit a support state and score new traces

```sh
otdr-dualview fit --config configs/data.example.json --cache cache/paper --seed 0 --shot 16 --output outputs/seed0_K16.pt --device cuda:0
otdr-dualview predict --state outputs/seed0_K16.pt --traces data/queries.npy --weights weights/dinov2_vits14_pretrain.pth --output outputs/query_predictions.npz --device cuda:0
```

`prediction` is a known-class label. `unknown_score` is a ranking score, **not a probability or a calibrated rejection decision**. A deployment threshold requires separate calibration and validation. Support states depend on the private support traces and are not uploaded.

## Reference results and interpretation

At K = 16, each closed-set support model uses 96 labelled traces. The archived test macro-F1 is **93.426 ± 1.121%** across 20 support draws. Separate reshape-memory ranking gives mean held-out-class AUROC **91.924%**. Full tables and per-draw metrics are in [reference_results](reference_results/README.md).

These results use an existing six-class split. All 5,013 validation labels were available for configuration selection; the test partition had been inspected during earlier development. Support draws reuse the same queries. The results do not establish independent-acquisition generalisation, a total study annotation budget of 96 labels, or superior runtime against the baselines. Acquisition groups and physical sampling-rate metadata are unavailable; the reshape grid is not a spatial sensing array.

## Attribution and versioning

The implementation uses DINOv2 through `timm`, with PCA/subspace modelling informed by SubspaceAD. See [THIRD_PARTY.md](THIRD_PARTY.md) for the distinction between borrowed components and this task-specific adaptation. Cite the exact commit or version tag alongside the manuscript; [CITATION.cff](CITATION.cff) currently describes software, not a published journal article.

Development changes belong on branches. Tags identify immutable snapshots; see [VERSIONING.md](docs/VERSIONING.md). The repository is publicly accessible for downloading and testing. No open-source licence has yet been selected for project-owned code; public visibility does not grant a general redistribution or reuse licence. Third-party code and weights retain their own terms.
