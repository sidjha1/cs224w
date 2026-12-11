"""Feature-group ablation for LightGBM (same settings as scripts/lgbm_fit.py).

    .venv/bin/python scripts/lgbm_ablate.py --seeds 0     # check that it works
    .venv/bin/python scripts/lgbm_ablate.py               # all sets, seeds 0 1 2 (skips finished runs)

Writes runs/release/lgbm_abl_<set>_s<seed>/predictions.csv.gz in the shared prediction format.
"""
import argparse
import csv
import gzip
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

REPO = Path(__file__).resolve().parents[1]

GROUPS = {
    "local": ["in_r_ohm", "in_x_ohm", "in_length_m", "in_amps", "in_kva"],
    "path": ["cum_r_ohm", "cum_x_ohm", "cum_length_m", "n_transformers_on_path", "n_regulators_on_path",
             "cum_xhl_percent", "min_amps_on_path", "min_kva_on_path"],
    "down": ["down_load_kw", "down_load_kvar", "down_pv_kw", "down_n_loads", "subtree_size", "n_children"],
}
SETS = {
    "local": ["node", "local"],
    "path": ["node", "path"],
    "local_down": ["node", "local", "down"],
    "local_path": ["node", "local", "path"],
}


def main():
    """Train one LightGBM per (feature set, seed) on log1p(HC) and write its predictions and run.json."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--splits-name", default="release")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--force", action="store_true", help="retrain even if a finished run exists")
    args = parser.parse_args()

    z = np.load(REPO / "runs" / "features" / f"prepared_{args.splits_name}.npz", allow_pickle=False)
    X, names, y, split = z["X"], [str(n) for n in z["names"]], z["y"], z["split"]
    samples, s, node = z["samples"], z["s"], z["node"]
    groups = dict(GROUPS)
    groups["node"] = names[:15]  # the first 15 prepared columns are the per-node features
    flat = [n for g in groups.values() for n in g]
    assert sorted(flat) == sorted(names), "feature groups must cover every column exactly once"
    print(f"dataset {z['dataset_id']}, {X.shape[0]} rows, groups: " + ", ".join(f"{k}={len(v)}" for k, v in groups.items()))
    train, val = split == "train", split == "val"

    for name in args.sets:
        cols = [names.index(n) for g in SETS[name] for n in groups[g]]
        col_names = [names[i] for i in cols]
        for seed in args.seeds:
            out = REPO / "runs" / "release" / f"lgbm_abl_{name}_s{seed}"
            if (out / "run.json").exists() and not args.force:
                print(f"skip {name} seed {seed} (already done)")
                continue
            params = dict(objective="regression_l1", metric="l1", learning_rate=0.05, num_leaves=63,
                          min_data_in_leaf=100, bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8,
                          seed=seed, num_threads=args.threads, verbose=-1)
            dtrain = lgb.Dataset(X[train][:, cols], label=np.log1p(y[train]), feature_name=col_names)
            dval = lgb.Dataset(X[val][:, cols], label=np.log1p(y[val]), reference=dtrain)
            start = time.time()
            booster = lgb.train(params, dtrain, num_boost_round=3000, valid_sets=[dval],
                                callbacks=[lgb.early_stopping(100, verbose=False)])
            fit_seconds = time.time() - start
            pred = np.clip(np.expm1(booster.predict(X[:, cols], num_iteration=booster.best_iteration)), 0, None)
            out.mkdir(parents=True, exist_ok=True)
            with gzip.open(out / "predictions.csv.gz", "wt", newline="") as handle:
                w = csv.writer(handle)
                w.writerow(["sample", "node", "y_pred", "y_true"])
                for i in range(len(pred)):
                    w.writerow([samples[s[i]], int(node[i]), f"{pred[i]:.6g}", f"{y[i]:.6g}"])
            summary = dict(set=name, columns=col_names, seed=seed, best_iteration=booster.best_iteration,
                           fit_seconds=fit_seconds, train_mae_kw=float(np.abs(pred - y)[train].mean()),
                           val_mae_kw=float(np.abs(pred - y)[val].mean()))
            (out / "run.json").write_text(json.dumps(summary, indent=2))   # written last = finished marker
            print(f"{name:10s} seed {seed}: {len(cols)} features, best iter {booster.best_iteration}, "
                  f"train MAE {summary['train_mae_kw']:.2f}, val MAE {summary['val_mae_kw']:.2f} kW ({fit_seconds:.0f}s)")


if __name__ == "__main__":
    main()
