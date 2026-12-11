"""Export the data behind the figures as small, committable files (docs/figures/data/).

    .venv/bin/python scripts/export_plot_data.py

test_predictions.csv.gz : one row per labeled TEST bus: ids, true HC (kW), grouping columns,
                          and the prediction of every model/seed (columns pred_<model>_s<seed>).
holdout_paired.csv      : MAE / mae_log per region, model, trained-on, seed (paired release-test feeders).
timing_summary.json     : per-graph timing used for the speed figure (LightGBM).
timing_sweepgnn.json    : per-graph timing for SweepGNN (scripts/time_sweepgnn.py).
"""
import csv
import gzip
import shutil

import numpy as np

from make_plots import DEFAULT_DATASET, MODELS, REPO, SEEDS, get_errors, load_index

DATA = REPO / "docs" / "figures" / "data"
DATA.mkdir(parents=True, exist_ok=True)
GROUPS = ["region", "environment", "scenario", "season", "hour", "depth_bin", "feeder_size_bin", "label_bin_kw"]


def main():
    """Write test_predictions.csv.gz and holdout_paired.csv for the non-graph models and copy the timing JSONs."""
    index = load_index(DEFAULT_DATASET)
    stored = {key: get_errors(index, key) for key, _, _ in MODELS}
    mask, y = stored["lgbm_tree"][0], stored["lgbm_tree"][1]
    rows = np.where(mask)[0]
    cols = {g: index.group_values(g)[mask] for g in GROUPS}
    pred_cols = [(f"pred_{key}_s{seed}", stored[key][2][k]) for key, _, _ in MODELS for k, seed in enumerate(SEEDS)]
    with gzip.open(DATA / "test_predictions.csv.gz", "wt", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["sample", "node", "feeder_id", "depth", "y_true_kw"] + GROUPS + [n for n, _ in pred_cols])
        for j, i in enumerate(rows):
            w.writerow([index.samples[index.s[i]], int(index.node[i]), index.feeders[index.feeder[i]],
                        int(index.depth[i]), f"{y[j]:.6g}"] + [cols[g][j] for g in GROUPS]
                       + [f"{p[j]:.6g}" for _, p in pred_cols])
    print(f"wrote {len(rows)} test buses x {len(pred_cols)} prediction columns")

    with open(DATA / "holdout_paired.csv", "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["region", "n_feeders", "model", "trained_on", "seed", "mae_kw", "mae_log"])
        for region in ("AUS", "GSO", "SFO"):
            idx = load_index(DEFAULT_DATASET, REPO / "configs" / "splits" / f"holdout_{region}_paired.json")
            n_feeders = len(set(idx.feeder[idx.select("test")]))
            for key, _, _ in MODELS:
                for trained_on, hold in (("release", None), (f"holdout_{region}", region)):
                    err_kw, err_log = get_errors(idx, key, hold)[3:5]
                    for k, seed in enumerate(SEEDS):
                        w.writerow([region, n_feeders, key, trained_on, seed,
                                    f"{err_kw[k].mean():.6g}", f"{err_log[k].mean():.6g}"])
    shutil.copy(REPO / "runs" / "timing" / "summary.json", DATA / "timing_summary.json")
    shutil.copy(REPO / "runs" / "timing" / "sweepgnn_summary.json", DATA / "timing_sweepgnn.json")
    print("wrote", DATA)


if __name__ == "__main__":
    main()
