"""Time LightGBM prediction per graph and combine with the PyTorch-side timings (no torch here).

    .venv/bin/python scripts/time_predict.py [--model runs/release/lgbm_tree_s0/model.txt]
Run scripts/time_prepare.py first: it writes runs/timing/features.npz (per-graph features and
load / feature-building times). This script adds the booster's per-graph predict time and writes
runs/timing/summary.json (copied to docs/figures/data/timing_summary.json by export_plot_data.py).
Kept in a separate process so LightGBM and PyTorch thread pools do not interfere.
"""
import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

REPO = Path(__file__).resolve().parents[1]


def main():
    """Time per-graph prediction at 1 and 4 threads and write the combined timing summary."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(REPO / "runs" / "release" / "lgbm_tree_s0" / "model.txt"))
    args = parser.parse_args()
    z = np.load(REPO / "runs" / "timing" / "features.npz")
    X, counts = z["X"], z["counts"]
    bounds = np.concatenate([[0], np.cumsum(counts)])  # rows of graph g are X[bounds[g]:bounds[g + 1]]
    booster = lgb.Booster(model_file=args.model)
    load_s, feat_s, opendss = z["load_s"].mean(), z["feat_s"].mean(), z["opendss_s"].mean()
    buses = counts.mean()
    summary = {"graphs": int(len(counts)), "mean_labeled_buses_per_graph": float(buses),
               "opendss_s_per_graph": float(opendss), "load_s_per_graph": float(load_s),
               "feature_s_per_graph": float(feat_s), "by_threads": {}}
    print(f"{len(counts)} graphs, {buses:.1f} labeled buses per graph on average")
    for threads in (1, 4):
        for g in range(10):      # warm-up, not timed
            booster.predict(X[bounds[g]:bounds[g + 1]], num_threads=threads)
        times = []
        for g in range(len(counts)):
            t0 = time.perf_counter()
            np.clip(np.expm1(booster.predict(X[bounds[g]:bounds[g + 1]], num_threads=threads)), 0, None)
            times.append(time.perf_counter() - t0)
        pred = float(np.mean(times))
        total_all = load_s + feat_s + pred
        total_mem = feat_s + pred
        summary["by_threads"][threads] = {"predict_s_per_graph": pred, "total_with_loading_s": float(total_all),
                                          "total_in_memory_s": float(total_mem),
                                          "speedup_vs_opendss_with_loading": float(opendss / total_all),
                                          "speedup_vs_opendss_in_memory": float(opendss / total_mem)}
        print(f"\nLightGBM predict threads={threads}:")
        print(f"  predict {pred * 1000:.2f} ms | features {feat_s * 1000:.1f} ms | load {load_s * 1000:.1f} ms per graph")
        print(f"  total with file loading {total_all * 1000:.1f} ms per graph "
              f"({total_all / buses * 1000:.3f} ms per bus), speedup {opendss / total_all:,.0f}x over OpenDSS")
        print(f"  total, graph already in memory {total_mem * 1000:.1f} ms per graph, speedup {opendss / total_mem:,.0f}x")
    print(f"\nOpenDSS search_seconds on the same graphs: {opendss:.2f} s per graph ({opendss / buses:.3f} s per bus)")
    (REPO / "runs" / "timing" / "summary.json").write_text(json.dumps(summary, indent=2))
    print("saved runs/timing/summary.json")


if __name__ == "__main__":
    main()
