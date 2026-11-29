# Reference results

CSV values are fractions in [0,1], except counts and IDs. Multiply metrics by 100 for percentages. SD is sample SD across support draws.

- `closed_raw.csv` / `closed_summary.csv`: final raw-PCA dual-view classifier, twenty draws at each K and partition.
- `open_heldout_raw.csv`: five held-out event tasks per draw; noise remains known.
- `open_raw.csv` / `open_summary.csv`: held-out tasks averaged within each draw, then across draws.
- `five_baselines_summary.csv`: archived matched-support comparison, including the proposed method. Baseline source implementations are outside this core package.
- `provenance.json`: source hashes and exported-table hashes, with private absolute paths removed.
- `environment.json`: original numerical environment.
- `migration_validation.json`: new packaging regression checks against the original implementation and saved results; read its scope before interpreting it as a full rerun.

These are actual archived experimental metrics, not illustrative numbers or freshly trained models. They do not contain raw signals, per-record predictions, private feature caches or checkpoint tensors. Support record indices in the protocol are identifiers within the private array order, not additional signal data.
