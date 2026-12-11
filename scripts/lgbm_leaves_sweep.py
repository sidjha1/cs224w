"""Validation-only num_leaves sweep for every LightGBM feature set (robustness check for the ablation).

    .venv/bin/python scripts/lgbm_leaves_sweep.py
Prints val MAE (kW), mean +- std over 3 seeds. Writes nothing; never touches the test split.
"""
from pathlib import Path

import lightgbm as lgb
import numpy as np

from lgbm_ablate import GROUPS

REPO = Path(__file__).resolve().parents[1]
SETS = {"node": ["node"], "local": ["node", "local"], "path": ["node", "path"],
        "local_path": ["node", "local", "path"], "all": ["node", "local", "path", "down"]}
LEAVES = [15, 31, 63, 127]
SEEDS = [0, 1, 2]


def main():
    """Print a feature-set x num_leaves table of validation MAE (kW)."""
    z = np.load(REPO / "runs" / "features" / "prepared_release.npz", allow_pickle=False)
    X, names, y, split = z["X"], [str(n) for n in z["names"]], z["y"], z["split"]
    groups = dict(GROUPS)
    groups["node"] = names[:15]
    train, val = split == "train", split == "val"
    print("val MAE (kW), mean +- std over seeds 0-2; default is 63 leaves\n")
    print(f"{'features':12s}" + "".join(f"{n:>16d}" for n in LEAVES))
    for name, gs in SETS.items():
        cols = [names.index(n) for g in gs for n in groups[g]]
        dtrain = lgb.Dataset(X[train][:, cols], label=np.log1p(y[train]), free_raw_data=False)
        dval = lgb.Dataset(X[val][:, cols], label=np.log1p(y[val]), reference=dtrain)
        line = f"{name:12s}"
        for leaves in LEAVES:
            maes = []
            for seed in SEEDS:
                params = dict(objective="regression_l1", metric="l1", learning_rate=0.05, num_leaves=leaves,
                              min_data_in_leaf=100, bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8,
                              seed=seed, num_threads=4, verbose=-1)
                booster = lgb.train(params, dtrain, num_boost_round=3000, valid_sets=[dval],
                                    callbacks=[lgb.early_stopping(100, verbose=False)])
                pred = np.clip(np.expm1(booster.predict(X[val][:, cols], num_iteration=booster.best_iteration)), 0, None)
                maes.append(np.abs(pred - y[val]).mean())
            line += f"{np.mean(maes):>10.2f}±{np.std(maes, ddof=1):<5.2f}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
