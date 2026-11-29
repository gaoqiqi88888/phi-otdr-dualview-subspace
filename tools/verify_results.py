"""Check exported metrics and provenance without access to private data."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reference_results"


def main():
    provenance = json.loads((R / "provenance.json").read_text(encoding="utf-8"))
    for name, expected in provenance["exported_results_sha256"].items():
        assert hashlib.sha256((R / name).read_bytes()).hexdigest() == expected, name
    for name, columns in [("closed", ["macro_f1", "accuracy", "balanced_accuracy"]),
                          ("open", ["auroc", "aupr", "fpr95", "oscr", "oscr_threshold_order", "known_macro_f1"])]:
        raw = pd.read_csv(R / f"{name}_raw.csv")
        summary = pd.read_csv(R / f"{name}_summary.csv").set_index(["split", "shot"])
        assert len(raw) == 200
        for key, group in raw.groupby(["split", "shot"]):
            assert sorted(group.seed.tolist()) == list(range(20))
            for col in columns:
                assert np.isclose(group[col].mean(), summary.loc[key, col + "_mean"], atol=1e-12, rtol=0)
                assert np.isclose(group[col].std(ddof=1), summary.loc[key, col + "_sd"], atol=1e-12, rtol=0)
    heldout = pd.read_csv(R / "open_heldout_raw.csv")
    assert len(heldout) == 1000
    assert (heldout.groupby(["split", "seed", "shot"]).size() == 5).all()
    print("PASS: exported hashes, 200 closed draws, 200 open draws, 1,000 held-out tasks and mean/SD summaries.")


if __name__ == "__main__":
    main()
