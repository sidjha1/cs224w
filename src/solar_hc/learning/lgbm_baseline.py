"""LightGBM baselines in the shared prediction format.

    # tree-path features (node features + cumulative r/x, depth, downstream load, ...)
    python -m solar_hc.learning.lgbm_baseline --features tree --seed 0
    # same model on node features only (no tree information)
    python -m solar_hc.learning.lgbm_baseline --features node --seed 0

Features are built once per dataset and cached in runs/features/. Fit uses train
buses only; early stopping uses val buses only. Predictions cover every labeled bus.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .evaluate import DEFAULT_DATASET, REPO, load_index, write_predictions

CACHE = REPO / "runs" / "features" / "tree_v1.npz"

TREE_NAMES = [
    "cum_r_ohm", "cum_x_ohm", "cum_length_m", "n_transformers_on_path", "n_regulators_on_path",
    "cum_xhl_percent", "min_amps_on_path", "min_kva_on_path",
    "in_r_ohm", "in_x_ohm", "in_length_m", "in_amps", "in_kva",
    "down_load_kw", "down_load_kvar", "down_pv_kw", "down_n_loads", "subtree_size",
    "n_children",
]


def graph_features(data, nf, ef):
    """Per-node features for one graph: the 15 node features plus 19 tree-path features."""
    x = data["x"].numpy().astype(np.float64)
    attr = data["edge_attr"].numpy().astype(np.float64)
    parent = data["parent_index"].numpy().astype(np.int64)
    depth = data["depth"].numpy().astype(np.int64)
    edge_index = data["edge_index"].numpy()
    direction = data["edge_direction"].numpy()
    n = len(x)

    # Incoming wire/transformer of each node (the edge from its parent), indexed by child.
    inc = np.zeros((n, attr.shape[1]))
    down = direction == 1
    inc[edge_index[1, down]] = attr[down]

    def col(*names):
        """Columns of the incoming-edge features by name."""
        return inc[:, [ef[k] for k in names]]

    r = col("r_00_ohm", "r_11_ohm", "r_22_ohm").max(1)   # max over phases: single-phase lines are zero-padded
    xr = col("x_00_ohm", "x_11_ohm", "x_22_ohm").max(1)
    length = inc[:, ef["length_m"]]
    is_xf, is_reg = inc[:, ef["is_transformer"]], inc[:, ef["is_regulator"]]
    xhl = inc[:, ef["xhl_percent"]]
    amps, kva = inc[:, ef["normal_amps"]], inc[:, ef["normal_kva"]]

    # Nodes grouped by depth, so parents are always processed before children.
    order = np.argsort(depth, kind="stable")
    bounds = np.searchsorted(depth[order], np.arange(depth.max() + 2))
    levels = [order[bounds[d]:bounds[d + 1]] for d in range(depth.max() + 1)]

    # Downward pass (root -> leaves): running totals along the path to the substation.
    path_add = np.stack([r, xr, length, is_xf, is_reg, xhl], 1)
    path = np.zeros((n, 6))
    path_lim = np.stack([np.where(amps > 0, amps, np.inf), np.where(kva > 0, kva, np.inf)], 1)
    path_min = np.full((n, 2), np.inf)
    for nodes in levels[1:]:
        p = parent[nodes]
        path[nodes] = path[p] + path_add[nodes]
        path_min[nodes] = np.minimum(path_min[p], path_lim[nodes])
    path_min[~np.isfinite(path_min)] = np.nan   # no limit seen on the path

    # Upward pass (leaves -> root): totals over the subtree below each node (including itself).
    sums = np.stack([x[:, nf["load_kw"]], x[:, nf["load_kvar"]], x[:, nf["existing_pv_kw"]],
                     x[:, nf["is_load"]], np.ones(n)], 1)
    for nodes in reversed(levels[1:]):
        np.add.at(sums, parent[nodes], sums[nodes])

    children = np.bincount(parent[parent >= 0], minlength=n)
    incoming = np.stack([r, xr, length, amps, kva], 1)
    return np.concatenate([x, path, path_min, incoming, sums, children[:, None]], 1)


def build_features(index, force=False):
    """Feature matrix with one row per labeled bus, in exactly index.y's order (cached)."""
    if CACHE.exists() and not force:
        z = np.load(CACHE, allow_pickle=False)
        if str(z["dataset_id"]) == index.dataset_id and len(z["X"]) == len(index.y):
            return z["X"], [str(n) for n in z["names"]]
        print("cached features do not match this dataset; rebuilding")
    first = index.root / "samples" / index.samples[0] / "feature_schema.json"
    schema = json.loads(first.read_text())
    nf = {k: i for i, k in enumerate(schema["node_features"])}
    ef = {k: i for i, k in enumerate(schema["edge_features"])}
    names = schema["node_features"] + TREE_NAMES
    blocks, all_nodes = [], []
    start = time.time()
    for i, sid in enumerate(index.samples):
        data = torch.load(index.root / "samples" / sid / "graph.pt", map_location="cpu", weights_only=True)
        nodes = torch.where(data["label_mask"].bool())[0].numpy()
        blocks.append(graph_features(data, nf, ef)[nodes].astype(np.float32))
        all_nodes.append(nodes)
        if i % 500 == 0:
            print(f"  features: graph {i}/{len(index.samples)} ({time.time() - start:.0f}s)")
    X = np.concatenate(blocks)
    counts = np.array([len(a) for a in all_nodes])
    if not (np.array_equal(np.concatenate(all_nodes), index.node)
            and np.array_equal(np.repeat(np.arange(len(counts)), counts), index.s)):
        raise RuntimeError("Feature rows are not aligned with the scorer's node order")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, X=X, names=np.array(names), dataset_id=index.dataset_id)
    print(f"built {X.shape[0]} x {X.shape[1]} features in {time.time() - start:.0f}s -> {CACHE}")
    return X, names


def spearman_table(X, y, names, mask, rows=150_000, seed=0):
    """Rank correlation of each tree feature with the label on training buses (sanity check)."""
    rng = np.random.default_rng(seed)
    idx = np.where(mask)[0]
    idx = rng.choice(idx, min(rows, len(idx)), replace=False)
    rank = lambda a: np.argsort(np.argsort(a)).astype(np.float64)
    print("Spearman correlation with HC label (train sample):")
    for j, name in enumerate(names):
        if name not in TREE_NAMES:
            continue
        v = X[idx, j].astype(np.float64)
        ok = np.isfinite(v)
        if ok.sum() < 100 or v[ok].std() == 0:
            print(f"  {name:26s}  n/a")
            continue
        print(f"  {name:26s} {np.corrcoef(rank(v[ok]), rank(y[idx][ok]))[0, 1]:+.3f}")


def main(argv=None):
    """Fit LightGBM on node (+ tree-path) features with early stopping on val and write predictions."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", choices=["tree", "node"], default="tree")
    parser.add_argument("--target", choices=["log", "raw"], default="log",
                        help="log: fit log1p(kW) with an L1 objective (like GCN's log_l1); raw: L1 on kW")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--splits", help="e.g. configs/splits/holdout_GSO.json")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--out")
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--num-leaves", type=int, default=63)
    parser.add_argument("--min-data-in-leaf", type=int, default=100)
    parser.add_argument("--max-rounds", type=int, default=3000)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--rebuild", action="store_true", help="recompute the cached features")
    parser.add_argument("--build-only", action="store_true", help="build features, print sanity checks, stop")
    args = parser.parse_args(argv)

    import lightgbm as lgb
    index = load_index(args.dataset, args.splits)
    print(f"dataset {index.dataset_id}, splits {index.splits_name}")
    X, names = build_features(index, force=args.rebuild)
    train, val = index.select("train"), index.select("val")
    spearman_table(X, index.y, names, train)
    if args.build_only:
        return
    if args.features == "node":
        X, names = X[:, :15], names[:15]

    fwd = (lambda a: np.log1p(a)) if args.target == "log" else (lambda a: a)
    inv = (lambda a: np.expm1(a)) if args.target == "log" else (lambda a: a)
    params = dict(objective="regression_l1", metric="l1", learning_rate=args.learning_rate,
                  num_leaves=args.num_leaves, min_data_in_leaf=args.min_data_in_leaf,
                  bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8,
                  seed=args.seed, num_threads=args.threads, verbose=-1)
    dtrain = lgb.Dataset(X[train], label=fwd(index.y[train]), feature_name=names)
    dval = lgb.Dataset(X[val], label=fwd(index.y[val]), reference=dtrain)
    start = time.time()
    booster = lgb.train(params, dtrain, num_boost_round=args.max_rounds, valid_sets=[dval],
                        callbacks=[lgb.early_stopping(args.patience), lgb.log_evaluation(100)])
    fit_seconds = time.time() - start
    start = time.time()
    pred = np.clip(inv(booster.predict(X, num_iteration=booster.best_iteration)), 0, None)
    predict_seconds = time.time() - start

    tag = f"lgbm_{args.features}" + ("" if index.splits_name == "release" else f"_{index.splits_name}")
    out = Path(args.out) if args.out else REPO / "runs" / "release" / f"{tag}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    path = write_predictions(out / "predictions.csv.gz", [index.samples[i] for i in index.s],
                             index.node, pred, index.y)
    booster.save_model(str(out / "model.txt"))
    summary = dict(args=vars(args), best_iteration=booster.best_iteration, fit_seconds=fit_seconds,
                   predict_seconds_all_rows=predict_seconds, n_rows=int(len(pred)),
                   train_mae_kw=float(np.abs(pred - index.y)[train].mean()),
                   val_mae_kw=float(np.abs(pred - index.y)[val].mean()))
    (out / "run.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"best iteration {booster.best_iteration}; train MAE {summary['train_mae_kw']:.2f} kW; "
          f"val MAE {summary['val_mae_kw']:.2f} kW")
    importance = sorted(zip(booster.feature_importance("gain"), names), reverse=True)[:10]
    print("top features by gain: " + ", ".join(f"{n} ({g / sum(booster.feature_importance('gain')):.0%})" for g, n in importance))
    print(f"wrote {len(pred)} predictions to {path}")


if __name__ == "__main__":
    main()
