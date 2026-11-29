"""Read-only validation of private data and fixed manuscript support identities."""
from pathlib import Path
import json
import numpy as np
from .encoder import sha256


def load_data(config_path):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    resolve = lambda key: (config_path.parent / config[key]).resolve()
    protocol = json.loads(resolve("protocol").read_text(encoding="utf-8"))
    paths = {key: resolve(key) for key in ("traces", "labels", "split")}
    for key, expected in protocol["data_sha256"].items():
        if sha256(paths[key]) != expected:
            raise ValueError(f"{key} hash does not match the manuscript dataset.")
    traces = np.load(paths["traces"], mmap_mode="r", allow_pickle=False)
    labels = np.load(paths["labels"], allow_pickle=False)
    with np.load(paths["split"], allow_pickle=False) as data:
        splits = {key: data[key].copy() for key in ("train", "validation", "test")}
    if traces.shape != (33415, 4096) or traces.dtype != np.float32:
        raise ValueError("Manuscript data must be float32 with shape (33415, 4096).")
    if labels.shape != (33415,) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Labels must be an integer vector of length 33415.")
    if not np.array_equal(np.bincount(labels, minlength=6), protocol["class_counts"]):
        raise ValueError("Unexpected class counts.")
    all_ids = np.concatenate(list(splits.values()))
    if not np.issubdtype(all_ids.dtype, np.integer) or not np.array_equal(np.sort(all_ids), np.arange(len(labels))):
        raise ValueError("Partitions must be disjoint and cover the dataset exactly once.")
    if [len(splits[k]) for k in ("train", "validation", "test")] != [23389, 5013, 5013]:
        raise ValueError("Unexpected partition sizes.")
    train = set(splits["train"].tolist())
    for seed in range(20):
        for c in range(6):
            ids = protocol["support_orders"][str(seed)][str(c)]
            if len(ids) != 16 or len(set(ids)) != 16 or not set(ids) <= train or not np.all(labels[ids] == c):
                raise ValueError(f"Invalid supports for seed={seed}, class={c}.")
    return config, protocol, traces, labels, splits, paths


def support_ids(protocol, seed, shot):
    return np.array([i for c in range(6) for i in protocol["support_orders"][str(seed)][str(c)][:shot]], dtype=np.int64)
