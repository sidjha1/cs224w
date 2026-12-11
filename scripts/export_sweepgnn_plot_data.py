"""Add GCN, SweepGNN and down-only SweepGNN to the shared figure data (same format as export_gnn_plot_data.py).

    python3 scripts/export_sweepgnn_plot_data.py [/path/to/checkout/with/runs]
Adds columns pred_<key>_s<seed> to docs/figures/data/test_predictions.csv.gz and the region-holdout
paired scores to docs/figures/data/holdout_paired.csv. Runs are selected exactly as in
scripts/report_tables.py (the final 300-epoch runs, by predictions path), not by model name: results/
also holds superseded 150-epoch runs and min-20-node scorings of the same models.
Every column is checked against its score record (same buses, same labels, same MAE).
"""
import argparse
import csv
import gzip
import math
from pathlib import Path

from export_gnn_plot_data import DATA, ROOT, table, write
from report_tables import MODELS, REGIONS, pick

KEYS = {"gcn-l8-admit-log": "gcn_l8", "sweepgnn": "sweepgnn", "sweepgnn-down-only-e300": "sweepgnn_down"}


def add_column(index, fields, rows, record, col, training_root):
    """Copy one run's test predictions into column `col`, checking it against its score record."""
    seen, total_error = set(), 0.0
    with gzip.open(training_root / record["predictions"], "rt") as handle:
        for p in csv.DictReader(handle):
            bus = (p["sample"], p["node"])
            if bus not in index:
                continue
            target = float(p["y_true"])
            assert bus not in seen and math.isclose(target, float(index[bus]["y_true_kw"]), rel_tol=1e-5, abs_tol=1e-5)
            seen.add(bus)
            index[bus][col] = p["y_pred"]
            total_error += abs(float(p["y_pred"]) - target)
    assert len(seen) == len(rows) == record["labeled_nodes"], (col, len(seen), len(rows))
    assert math.isclose(total_error / len(rows), record["metrics"]["mae_kw"]["value"], abs_tol=.002), col
    if col not in fields:
        fields.append(col)


def paired_row(record, region, key, trained_on):
    """One holdout_paired.csv row (region, model, trained-on split, seed, MAE kW, MAE log) from a score record."""
    m = record["metrics"]
    return dict(region=region, n_feeders=record["feeders"], model=key, trained_on=trained_on, seed=record["seed"],
                mae_kw=f"{m['mae_kw']['value']:.6g}", mae_log=f"{m['mae_log']['value']:.6g}")


def export(training_root):
    """Add release-test prediction columns and paired region-holdout rows for every model in KEYS."""
    path = DATA / "test_predictions.csv.gz"
    fields, rows = table(path, gzip.open)
    index = {(r["sample"], r["node"]): r for r in rows}
    assert len(index) == len(rows)
    paired = []
    for _, model, release_prefix, holdout_dir, _ in MODELS:
        key = KEYS[model]
        release = sorted(pick(model, release_prefix), key=lambda r: r["seed"])
        assert [r["seed"] for r in release] == [0, 1, 2], (model, [r["seed"] for r in release])
        for record in release:
            add_column(index, fields, rows, record, f"pred_{key}_s{record['seed']}", training_root)
        for region in REGIONS:
            split = f"holdout_{region}_paired"
            for record in pick(model, f"{holdout_dir}/holdout_{region}_s", splits=split):
                paired.append(paired_row(record, region, key, f"holdout_{region}"))
            for record in pick(model, release_prefix, splits=split, trained_on="release"):
                paired.append(paired_row(record, region, key, "release"))
        print(f"{model}: 3 release columns, {sum(r['model'] == key for r in paired)} paired holdout rows")
    paired_path = DATA / "holdout_paired.csv"
    header, previous = table(paired_path, open)
    write(path, gzip.open, fields, rows)
    keys = set(KEYS.values())
    write(paired_path, open, header, [r for r in previous if r["model"] not in keys] + paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_root", nargs="?", type=Path, default=ROOT,
                        help="checkout whose runs/ holds the prediction files (default: this one)")
    export(parser.parse_args().training_root)
