"""Manuscript PCA classification and calibrated reshape-memory ranking."""
import numpy as np
import torch
from .views import VIEWS, make_images
from .encoder import encode_images

SHOTS = (1, 2, 4, 8, 16)


def fit_pca(support):
    mean = support.mean(0)
    centered = support - mean
    q = min(64, len(support) - 1, support.shape[1])
    if q < 1:
        return mean, support.new_empty((support.shape[1], 0))
    _, singular, vectors = torch.pca_lowrank(centered, q=q, center=False, niter=3)
    explained = singular.square()
    cumulative = torch.cumsum(explained, 0) / explained.sum().clamp_min(1e-12)
    rank = int(torch.searchsorted(cumulative, torch.tensor(.99, device=support.device)).item()) + 1
    return mean, vectors[:, :min(rank, q)]


def internal_memory_scale(support):
    similarity = support @ support.T
    similarity.fill_diagonal_(-float("inf"))
    distance = (2 - 2 * similarity.max(1).values).clamp_min(0).sqrt()
    return distance.median().clamp_min(1e-4)


def _validate_features(features):
    if set(features) != set(VIEWS):
        raise ValueError(f"Exactly these views are required: {VIEWS}")
    shapes = [tuple(features[v].shape) for v in VIEWS]
    if len(set(shapes)) != 1 or len(shapes[0]) != 3 or shapes[0][1:] != (144, 384) or not shapes[0][0]:
        raise ValueError("Each view must have the same nonempty (N, 144, 384) shape.")
    if any(f.dtype != torch.float32 for f in features.values()):
        raise ValueError("Features must be FP32 values restored from the FP16 token cache.")
    if len({f.device for f in features.values()}) != 1:
        raise ValueError("Views must share one device.")
    if any(not torch.isfinite(f).all() for f in features.values()):
        raise ValueError("Features must be finite.")


@torch.inference_mode()
def fit_state(features_by_view, labels, seed=0, k=16):
    _validate_features(features_by_view)
    labels = np.asarray(labels)
    if k not in SHOTS or seed not in range(20):
        raise ValueError("Manuscript protocol supports K=1,2,4,8,16 and seeds 0..19.")
    if labels.ndim != 1 or len(labels) != len(features_by_view[VIEWS[0]]) or not np.isin(labels, range(6)).all():
        raise ValueError("Labels must be one-dimensional class IDs in 0..5, aligned with features.")
    classes = sorted(set(labels.tolist()))
    if any(np.count_nonzero(labels == c) != k for c in classes):
        raise ValueError("Exactly K distinct support traces per represented class are required.")
    state = {"classes": classes, "views": {}, "seed": seed, "k": k, "format_version": 1}
    for vi, view in enumerate(VIEWS):
        features = features_by_view[view]
        state["views"][view] = []
        for c in classes:
            support = features[np.flatnonzero(labels == c)].reshape(-1, 384)
            torch.manual_seed(61000 + vi * 10000 + seed * 100 + SHOTS.index(k) * 10 + c)
            mean, basis = fit_pca(support)
            obj = {"mean": mean, "basis": basis}
            if view == "reshape64":
                obj.update(memory=support.half(), memory_scale=internal_memory_scale(support))
            state["views"][view].append(obj)
    return state


def without_class(state, unknown_class):
    """Exclude a class without refitting independent states of the other classes."""
    keep = [i for i, c in enumerate(state["classes"]) if c != unknown_class]
    if len(keep) == len(state["classes"]) or not keep:
        raise ValueError("Held-out class must exist and leave at least one known class.")
    return {**state, "classes": [state["classes"][i] for i in keep],
            "views": {v: [state["views"][v][i] for i in keep] for v in VIEWS}}


@torch.inference_mode()
def score_features(features_by_view, state):
    _validate_features(features_by_view)
    per_view, memory = [], []
    for view in VIEWS:
        features = features_by_view[view]
        flat = features.reshape(-1, 384)
        values = []
        for obj in state["views"][view]:
            centered = flat - obj["mean"]
            r2 = centered.square().sum(1)
            if obj["basis"].shape[1]:
                r2 = r2 - (centered @ obj["basis"]).square().sum(1)
            values.append(r2.clamp_min(0).sqrt().reshape(len(features), 144).mean(1))
            if view == "reshape64":
                similarity = (flat.half() @ obj["memory"].T).max(1).values.float()
                distance = (2 - 2 * similarity).clamp_min(0).sqrt() / obj["memory_scale"]
                memory.append(distance.reshape(len(features), 144).mean(1))
        per_view.append(torch.stack(values, dim=1))
    # Keep historical arithmetic order; algebraic rewriting can change rounding.
    scores = (per_view[0] + per_view[1] + per_view[0]) / 3
    memory_scores = torch.stack(memory, dim=1)
    classes = torch.tensor(state["classes"], device=scores.device)
    return {"prediction": classes[scores.argmin(1)], "class_scores": scores,
            "memory_class_scores": memory_scores, "unknown_score": memory_scores.min(1).values}


@torch.inference_mode()
def predict_batch(traces, backbone, state, device="cpu"):
    features = {v: encode_images(backbone, make_images(traces, v, device)) for v in VIEWS}
    return score_features(features, state)
