# Reproducibility contract

## Numerical path

1. Centre each trace and divide by its mean-removed RMS, floored at 1e-6.
2. Log-STFT: Hann window 128, FFT 128, hop 32, centred frames, reflection padding, one-sided spectrum, log1p magnitude. Reshape: row-major 64 x 64. Both use bilinear resizing to 168 x 168, sample-SD image standardisation, clipping to [-3,3], remapping to [0,1], three identical channels and ImageNet channel normalisation.
3. DINOv2-S/14 runs all twelve blocks. Average patch-token outputs from zero-based blocks 8–11; L2-normalise in FP32, round through FP16 storage and restore FP32. Each view has 144 x 384 values. CUDA encoding uses FP16 autocast; the encoder remains in evaluation mode.
4. For each class and view, use `torch.pca_lowrank` with three power iterations and rank cap 64. Retain 99% of variance within the approximate capped spectrum, not 99% of the full covariance spectrum. The seed formula and support identities are recorded in `configs/paper_protocol.json`.
5. Average raw Euclidean PCA residuals over query tokens. Keep the historical arithmetic `(STFT + reshape + STFT) / 3`. There is no learned fusion layer.
6. Reshape memory stores FP16 support tokens. Query-memory distances use clipped dot-product distance `sqrt(max(2 - 2 dot, 0))`; finite-precision tokens make this an approximation to unit-vector Euclidean distance. The scale uses FP32 support dot products and a leave-one-token-out median, floored at 1e-4. Other tokens from the same trace are eligible. Do not re-normalise the rounded tokens.

Fixed supports are loaded from the recorded index lists rather than regenerated from an assumed random-number implementation. Dataset hashes protect their meaning. Twenty draws use nested K prefixes, shared across methods. Different GPUs, PyTorch/timm versions or batching may change floating-point values; a seed alone does not guarantee bitwise portability.

## Evaluation

Closed-set evaluation contains all six classes. Open-set evaluation excludes each of the five event classes in turn while noise stays known. Fitting a class subspace is independent of other classes; excluding its columns before scoring is equivalent to excluding that class state. No held-out tokens enter any retained class model.

Within each support draw, average the five held-out-class metrics. Then report mean and sample SD over draws. Query records are fixed, so this SD does not measure across-acquisition uncertainty. The core evaluator has no hyperparameter search, early stopping or threshold calibration.

The reference OSCR retains the original threshold construction, <= acceptance and NumPy default `argsort` ordering of equal false-positive rates. `oscr_threshold_order` additionally reports monotone-threshold integration. This explicit legacy convention avoids silently changing archived results; AUROC, average precision and FPR95 use scikit-learn. A single-draw smoke run correctly has undefined sample SD.

## Verification versus a complete rerun

`reference_results/migration_validation.json` describes exactly what was tested during packaging: fresh support-state fitting, comparisons against saved distances, archived metric recomputation and live signal inference. It is not a fresh independent dataset evaluation or evidence of new training. `reference_results/*.csv` are exported historical experiment results.

The extraction command produces a new complete dual-view cache. The evaluation command can rerun the core method over all 20 draws, five K values and both partitions once private inputs are supplied. Baseline retraining, all component ablations, readout diagnostics and figure production are outside this first core-code package.

## Recorded environment

Python 3.14.6; torch 2.12.1+cu132; torchvision 0.27.1+cu132; timm 1.0.31; NumPy 2.4.4; pandas 3.1.1; SciPy 1.18.0; scikit-learn 1.9.0; RTX 4090. Six CPU threads, TF32 matrix multiplication disabled. See JSON receipts for the actual validation environment. Install CUDA wheels according to the PyTorch distribution instructions, not by assuming an arbitrary system CUDA toolkit will match.

## Remaining scientific boundaries

The study used labelled validation data and historically inspected test data. No independent acquisition-group metadata are available. No physical sampling rate is asserted. The method's weakest low-K cases, uncertainty about cross-acquisition generalisation, and absence of a deployment threshold remain limitations. Code versioning does not remove these experimental constraints.
