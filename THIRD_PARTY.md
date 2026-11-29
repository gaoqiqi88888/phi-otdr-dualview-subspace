# Attribution and terms

The project-owned implementation packages signal transforms and decision rules from the authors' local experiments. Dependencies are installed normally; their source trees, model weights and datasets are not vendored here.

- **DINOv2**: Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, arXiv:2304.07193. [Source](https://github.com/facebookresearch/dinov2). This supplies the externally pretrained visual representation; it is not a model trained from scratch in this work. Downloaded weights remain subject to their upstream terms.
- **timm**: [pytorch-image-models](https://github.com/huggingface/pytorch-image-models), used to instantiate `vit_small_patch14_dinov2`. The checkpoint loader removes the unused mask token and verifies a strict state match.
- **SubspaceAD**: Lendering, Akdag and Bondarev, *SubspaceAD: Training-Free Few-Shot Anomaly Detection via Subspace Modeling*, CVPR 2026. Frozen visual tokens and PCA residual modelling inform the method. The present implementation adapts those ideas to whole-trace multiclass Φ-OTDR recognition; it is not the official SubspaceAD implementation or a claim of inventing PCA.
- **PyTorch, NumPy, pandas and scikit-learn** implement tensor operations, data handling and metrics. See each upstream project's licence and citation instructions.

The optional reference baseline table includes local waveform networks, MiniROCKET, SimpleShot adapted and SubspaceAD-style. Their original papers and the manuscript define attribution and adaptation boundaries. Source-paper performance numbers are not substituted for local measurements.

No open-source licence is granted here for project-owned code yet. Its authors will choose public distribution terms before an open-source release. This does not modify any dependency's existing licence.
