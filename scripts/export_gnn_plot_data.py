"""Add final log-L1 GNN results (GraphSAGE-8, GATv2-16, GINE-8) to the figure tables created by export_plot_data.py.

    python3 scripts/export_gnn_plot_data.py [/path/to/training/checkout]

Adds pred_<model>_s<seed> columns to docs/figures/data/test_predictions.csv.gz and replaces
these models' rows in docs/figures/data/holdout_paired.csv, using the score records in
results/<model>__*.json. Pass the training worktree as the argument if its runs/ directory
(which holds the prediction files) lives elsewhere. Each column is checked against its
score record (same buses, same labels, same MAE).
"""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/figures/data"
MODELS = ("sage-l8-logl1", "gatv2-l16-logl1", "gine-l8-logl1")


def table(path, opener):
    """Read a CSV with `opener` (open or gzip.open); return (fieldnames, list of row dicts)."""
    with opener(path, "rt", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def write(path, opener, fields, rows):
    """Write row dicts to a CSV atomically (temp file, then rename)."""
    tmp = path.with_suffix(".tmp")
    with opener(tmp, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def export(training_root):
    """Merge every MODELS score record into the two figure tables; prediction paths resolve under `training_root`."""
    path = DATA / "test_predictions.csv.gz"
    fields, rows = table(path, gzip.open)
    index = {(r["sample"], r["node"]): r for r in rows}
    assert len(index) == len(rows)
    paired = []
    for model in MODELS:
        key = model.replace("-", "_")
        for file in sorted((ROOT / "results").glob(f"{model}__*.json")):
            score = json.loads(file.read_text())
            split, seed = score["splits"], score["seed"]
            if split.endswith("_paired"):
                metrics = score["metrics"]
                paired.append(dict(region=split.split("_")[1], n_feeders=score["feeders"],
                                   model=key, trained_on=score["trained_on"], seed=seed,
                                   mae_kw=f"{metrics['mae_kw']['value']:.6g}",
                                   mae_log=f"{metrics['mae_log']['value']:.6g}"))
            if split != "release":
                continue
            col = f"pred_{key}_s{seed}"
            seen = set()
            total_error = 0.0
            with gzip.open(training_root / score["predictions"], "rt") as handle:
                for p in csv.DictReader(handle):
                    bus = (p["sample"], p["node"])
                    if bus not in index:
                        continue
                    target = float(p["y_true"])
                    assert bus not in seen and math.isclose(target, float(index[bus]["y_true_kw"]), rel_tol=1e-5, abs_tol=1e-5)
                    seen.add(bus)
                    index[bus][col] = p["y_pred"]
                    total_error += abs(float(p["y_pred"]) - target)
            assert len(seen) == len(rows) == score["labeled_nodes"]
            assert math.isclose(total_error / len(rows), score["metrics"]["mae_kw"]["value"], abs_tol=.002)
            if col not in fields:
                fields.append(col)
    paired_path = DATA / "holdout_paired.csv"
    header, previous = table(paired_path, open)
    model_keys = {model.replace("-", "_") for model in MODELS}
    write(path, gzip.open, fields, rows)
    write(paired_path, open, header, [r for r in previous if r["model"] not in model_keys] + paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_root", nargs="?", type=Path, default=ROOT)
    export(parser.parse_args().training_root)
