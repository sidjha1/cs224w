"""Fit LightGBM on a prepared .npz and write predictions in the shared format.

Reads runs/features/prepared_<splits>.npz (built by solar_hc.learning.lgbm_prepare), trains an
L1 regressor (on log1p(kW) by default) with early stopping on the val split, and writes
runs/release/lgbm_<features>[_<splits>]_s<seed>/{predictions.csv.gz, model.txt, run.json}.
`--features node` keeps only the 15 per-node columns; `tree` adds the path / subtree aggregates.

    .venv/bin/python scripts/lgbm_fit.py --features tree --seed 0
    .venv/bin/python scripts/lgbm_fit.py --features tree --seed 0 --splits-name holdout_GSO
"""
import argparse
import csv
import gzip
import json
import time
from pathlib import Path

import numpy as np
import lightgbm as lgb

REPO = Path(__file__).resolve().parents[1]


def main():
    """Parse flags, fit the booster, and write predictions, model and summary."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", choices=["tree", "node"], default="tree")
    parser.add_argument("--target", choices=["log", "raw"], default="log")
    parser.add_argument("--splits-name", default="release")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out")
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--num-leaves", type=int, default=63)
    parser.add_argument("--min-data-in-leaf", type=int, default=100)
    parser.add_argument("--max-rounds", type=int, default=3000)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    z = np.load(REPO / "runs" / "features" / f"prepared_{args.splits_name}.npz", allow_pickle=False)
    X, names, y, split = z["X"], [str(n) for n in z["names"]], z["y"], z["split"]
    samples, s, node = z["samples"], z["s"], z["node"]
    print(f"dataset {z['dataset_id']}, splits {z['splits_name']}, {X.shape[0]} rows")
    train, val = split == "train", split == "val"
    if args.features == "node":
        X, names = X[:, :15], names[:15]

    # Target transform and its inverse; predictions are mapped back to kW and clipped at 0.
    fwd = np.log1p if args.target == "log" else (lambda a: a)
    inv = np.expm1 if args.target == "log" else (lambda a: a)
    params = dict(objective="regression_l1", metric="l1", learning_rate=args.learning_rate,
                  num_leaves=args.num_leaves, min_data_in_leaf=args.min_data_in_leaf,
                  bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8,
                  seed=args.seed, num_threads=args.threads, verbose=-1)
    dtrain = lgb.Dataset(X[train], label=fwd(y[train]), feature_name=names)
    dval = lgb.Dataset(X[val], label=fwd(y[val]), reference=dtrain)
    start = time.time()
    booster = lgb.train(params, dtrain, num_boost_round=args.max_rounds, valid_sets=[dval],
                        callbacks=[lgb.early_stopping(args.patience), lgb.log_evaluation(100)])
    fit_seconds = time.time() - start
    start = time.time()
    pred = np.clip(inv(booster.predict(X, num_iteration=booster.best_iteration)), 0, None)
    predict_seconds = time.time() - start

    tag = f"lgbm_{args.features}" + ("" if args.splits_name == "release" else f"_{args.splits_name}")
    out = Path(args.out) if args.out else REPO / "runs" / "release" / f"{tag}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "predictions.csv.gz", "wt", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample", "node", "y_pred", "y_true"])
        for i in range(len(pred)):
            writer.writerow([samples[s[i]], int(node[i]), f"{pred[i]:.6g}", f"{y[i]:.6g}"])
    booster.save_model(str(out / "model.txt"))
    summary = dict(args=vars(args), best_iteration=booster.best_iteration, fit_seconds=fit_seconds,
                   predict_seconds_all_rows=predict_seconds, n_rows=int(len(pred)),
                   train_mae_kw=float(np.abs(pred - y)[train].mean()),
                   val_mae_kw=float(np.abs(pred - y)[val].mean()))
    (out / "run.json").write_text(json.dumps(summary, indent=2))
    print(f"best iteration {booster.best_iteration}; train MAE {summary['train_mae_kw']:.2f} kW; "
          f"val MAE {summary['val_mae_kw']:.2f} kW")
    gain = booster.feature_importance("gain")
    top = sorted(zip(gain, names), reverse=True)[:10]
    print("top features by gain: " + ", ".join(f"{n} ({g / gain.sum():.0%})" for g, n in top))
    print(f"wrote {len(pred)} predictions to {out / 'predictions.csv.gz'}")


if __name__ == "__main__":
    main()
