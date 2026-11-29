"""Portable extraction, manuscript evaluation, support fitting and inference."""
from pathlib import Path
import argparse
import json
import platform
import importlib.metadata
import numpy as np
import pandas as pd
import torch
from .data import load_data, support_ids
from .views import VIEWS, make_images
from .encoder import load_backbone, encode_images, sha256, WEIGHTS_SHA256
from .model import SHOTS, fit_state, score_features, predict_batch
from .metrics import closed_metrics, open_metrics


def environment():
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {p: importlib.metadata.version(p) for p in ("torch", "torchvision", "numpy", "timm", "pandas", "scikit-learn")},
            "cuda": torch.version.cuda, "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "tf32_cudnn": torch.backends.cudnn.allow_tf32}


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding="utf-8")


def fresh_directory(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def to_device(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_device(v, device) for v in obj]
    return obj


def extract(args):
    config, protocol, traces, _, splits, paths = load_data(args.config)
    ids = np.unique(np.concatenate([splits["validation"], splits["test"],
                                    *[support_ids(protocol, seed, 16) for seed in range(20)]]))
    model = load_backbone(args.weights, args.device)
    out = fresh_directory(args.output)
    np.save(out / "indices.npy", ids)
    for view in VIEWS:
        features = np.lib.format.open_memmap(out / f"{view}.npy", mode="w+", dtype=np.float16,
                                            shape=(len(ids), 144, 384))
        for start in range(0, len(ids), 24):
            batch = np.array(traces[ids[start:start + 24]], dtype=np.float32)
            tokens = encode_images(model, make_images(batch, view, args.device))
            features[start:start + 24] = tokens.cpu().half().numpy()
            if start % 240 == 0:
                print(f"{view}: {min(start + 24, len(ids))}/{len(ids)}", flush=True)
        features.flush()
        del features
    files = ["indices.npy", *[f"{v}.npy" for v in VIEWS]]
    save_json(out / "manifest.json", {"format_version": 1, "weights_sha256": WEIGHTS_SHA256,
              "data_sha256": {k: sha256(p) for k, p in paths.items()}, "records": len(ids),
              "protocol_sha256": sha256(Path(args.config).resolve().parent / config["protocol"]),
              "files_sha256": {name: sha256(out / name) for name in files}, "environment": environment()})


def load_cache(path, protocol):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["weights_sha256"] != WEIGHTS_SHA256:
        raise ValueError("Wrong cache backbone.")
    if any(manifest["data_sha256"].get(k) != v for k, v in protocol["data_sha256"].items()):
        raise ValueError("Cache dataset identity differs from the manuscript protocol.")
    for name in ["indices.npy", *[f"{v}.npy" for v in VIEWS]]:
        if sha256(path / name) != manifest["files_sha256"].get(name):
            raise ValueError(f"Cache hash mismatch: {name}")
    ids = np.load(path / "indices.npy", allow_pickle=False)
    if ids.ndim != 1 or len(np.unique(ids)) != len(ids) or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("Cache indices must be unique integers.")
    features = {v: np.load(path / f"{v}.npy", mmap_mode="r", allow_pickle=False) for v in VIEWS}
    if any(f.shape != (len(ids), 144, 384) or f.dtype != np.float16 for f in features.values()):
        raise ValueError("Unexpected cached feature shape or dtype.")
    lookup = {int(value): i for i, value in enumerate(ids)}
    return features, lookup


def take(features, lookup, indices, device):
    positions = [lookup[int(i)] for i in indices]
    return {v: torch.from_numpy(np.array(f[positions], dtype=np.float32)).to(device) for v, f in features.items()}


def evaluate(args):
    _, protocol, _, labels, splits, paths = load_data(args.config)
    features, lookup = load_cache(args.cache, protocol)
    out = fresh_directory(args.output)
    closed, opened = [], []
    for seed in args.seeds:
        for shot in args.shots:
            ids = support_ids(protocol, seed, shot)
            state = fit_state(take(features, lookup, ids, args.device), labels[ids], seed, shot)
            for split in args.splits:
                query_ids = splits[split]
                pieces = {k: [] for k in ("prediction", "class_scores", "memory_class_scores", "unknown_score")}
                for start in range(0, len(query_ids), 48):
                    result = score_features(take(features, lookup, query_ids[start:start + 48], args.device), state)
                    for key, value in result.items():
                        pieces[key].append(value.cpu().numpy())
                scores = {key: np.concatenate(value) for key, value in pieces.items()}
                y = labels[query_ids]
                metadata = {"split": split, "seed": seed, "shot": shot}
                closed.append({**metadata, **closed_metrics(y, scores["prediction"])})
                for unknown in range(5):
                    opened.append({**metadata, "unknown_class": protocol["class_names"][unknown],
                                   **open_metrics(y, scores["class_scores"], scores["memory_class_scores"], unknown)})
                np.savez_compressed(out / f"{split}_seed{seed}_K{shot}.npz", query_indices=query_ids,
                                    query_labels=y, support_indices=ids, **scores)
                print(f"{split} seed={seed} K={shot} F1={closed[-1]['macro_f1']:.6f}", flush=True)
    cl, op = pd.DataFrame(closed), pd.DataFrame(opened)
    open_columns = ["auroc", "aupr", "fpr95", "oscr", "oscr_threshold_order", "known_macro_f1"]
    by_draw = op.groupby(["split", "seed", "shot"], as_index=False)[open_columns].mean()
    for name, frame in [("closed_raw", cl), ("open_heldout_raw", op), ("open_raw", by_draw)]:
        frame.to_csv(out / f"{name}.csv", index=False)
    for name, frame, columns in [("closed", cl, ["accuracy", "macro_f1", "balanced_accuracy"]), ("open", by_draw, open_columns)]:
        summary = frame.groupby(["split", "shot"])[columns].agg(["mean", "std", "count"])
        summary.columns = ["_".join(col).replace("_std", "_sd") for col in summary.columns]
        summary.to_csv(out / f"{name}_summary.csv")
    save_json(out / "receipt.json", {"seeds": args.seeds, "shots": args.shots, "splits": args.splits,
              "closed_evaluations": len(cl), "heldout_evaluations": len(op), "neural_gradient_updates": 0,
              "data_sha256": {k: sha256(p) for k, p in paths.items()}, "environment": environment(),
              "cache_manifest_sha256": sha256(Path(args.cache) / "manifest.json"),
              "note": "Sample SD across support draws; one draw has undefined SD. Historical test split, not independent acquisition validation."})


def fit(args):
    _, protocol, _, labels, _, _ = load_data(args.config)
    features, lookup = load_cache(args.cache, protocol)
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    ids = support_ids(protocol, args.seed, args.shot)
    state = fit_state(take(features, lookup, ids, args.device), labels[ids], args.seed, args.shot)
    state["support_indices"] = ids.tolist()
    state["weights_sha256"] = WEIGHTS_SHA256
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(to_device(state, "cpu"), args.output)


def predict(args):
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    state = torch.load(args.state, map_location=args.device, weights_only=True)
    if state.get("format_version") != 1 or state.get("weights_sha256") != WEIGHTS_SHA256:
        raise ValueError("Unsupported support-state format or backbone identity.")
    backbone = load_backbone(args.weights, args.device)
    traces = np.load(args.traces, mmap_mode="r", allow_pickle=False)
    if traces.ndim != 2 or traces.shape[1] != 4096 or not len(traces):
        raise ValueError("Expected nonempty N x 4096 traces.")
    pieces = {k: [] for k in ("prediction", "class_scores", "memory_class_scores", "unknown_score")}
    for start in range(0, len(traces), 24):
        result = predict_batch(np.array(traces[start:start + 24], dtype=np.float32), backbone, state, args.device)
        for key, value in result.items():
            pieces[key].append(value.cpu().numpy())
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("xb") as stream:
        np.savez_compressed(stream, classes=state["classes"], **{k: np.concatenate(v) for k, v in pieces.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("extract", "evaluate", "fit", "predict"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--output", required=True, help="New output path; existing outputs are never overwritten")
        cmd.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
        if name != "predict":
            cmd.add_argument("--config", default="configs/data.example.json")
        if name in ("extract", "predict"):
            cmd.add_argument("--weights", required=True)
        if name in ("evaluate", "fit"):
            cmd.add_argument("--cache", required=True)
        if name == "evaluate":
            cmd.add_argument("--seeds", type=int, nargs="+", choices=range(20), default=list(range(20)))
            cmd.add_argument("--shots", type=int, nargs="+", choices=SHOTS, default=list(SHOTS))
            cmd.add_argument("--splits", nargs="+", choices=("validation", "test"), default=["validation", "test"])
        if name == "fit":
            cmd.add_argument("--seed", type=int, choices=range(20), default=0)
            cmd.add_argument("--shot", type=int, choices=SHOTS, default=16)
        if name == "predict":
            cmd.add_argument("--state", required=True)
            cmd.add_argument("--traces", required=True)
        cmd.set_defaults(function=globals()[name])
    args = parser.parse_args()
    if args.command == "evaluate":
        for name in ("seeds", "shots", "splits"):
            values = getattr(args, name)
            if len(values) != len(set(values)):
                parser.error(f"Duplicate --{name} values would repeat and overwrite evaluations.")
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.function(args)


if __name__ == "__main__":
    main()
