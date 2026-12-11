"""Time SweepGNN inference per graph, on the same 200 test graphs as scripts/time_prepare.py.

    .venv/bin/python scripts/time_sweepgnn.py
Writes runs/timing/sweepgnn_summary.json and prints a table. Protocol matches the LightGBM timing:
same graphs (seed 0), 10 warm-up graphs, CPU, 1 and 4 threads, one graph at a time.
  load    = torch.load + tree checks + edge-direction split (data.load_graph)
  prepare = collate_trees (depth schedule for the sweeps)
  predict = model forward, softplus head, labeled buses only
Also checks that the timed predictions match the run's predictions.csv.gz.
"""
import argparse
import gzip
import json
import time

import numpy as np
import torch

from solar_hc.learning.data import collate_trees, load_graph
from solar_hc.learning.evaluate import DEFAULT_DATASET, REPO, load_index, sample_id
from solar_hc.learning.model import load_checkpoint

MODELS = {
    "sweepgnn": "runs/release/sweepgnn_main_final/main_s0/best.pt",
    "sweepgnn-down-only": "runs/release/sweepgnn_down_final/down_only_s0/best.pt",
}


def reference_predictions(run_dir, samples):
    """{(sample, node): predicted kW} from a run's predictions.csv.gz, restricted to `samples`."""
    want, out = set(samples), {}
    with gzip.open(run_dir / "predictions.csv.gz", "rt") as f:
        next(f)
        for line in f:
            s, node, pred, _ = line.rstrip("\n").split(",")
            if s in want:
                out[(s, int(node))] = float(pred)
    return out


def main():
    """Time both SweepGNN checkpoints per graph (1 and 4 threads) and batched; check against saved predictions."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    index = load_index(DEFAULT_DATASET)
    test = [i for i, m in enumerate(index.meta) if m["split"] == "test"]
    rng = np.random.default_rng(args.seed)   # same draw as scripts/time_prepare.py
    pick = sorted(rng.choice(test, min(args.n, len(test)), replace=False).tolist())
    names = [index.samples[i] for i in pick]
    paths = [index.root / "samples" / s / "graph.pt" for s in names]
    manifest = json.loads((index.root / "dataset_manifest.json").read_text())["samples"]
    opendss = {sample_id(e["graph_path"]): e["search_seconds"] for e in manifest}
    opendss_s = float(np.mean([opendss[s] for s in names]))

    graphs = [load_graph(p) for p in paths]
    buses = float(np.mean([int(g.label_mask.sum()) for g in graphs]))
    summary = {"graphs": len(paths), "mean_labeled_buses_per_graph": buses,
               "mean_nodes_per_graph": float(np.mean([len(g.x) for g in graphs])),
               "max_depth_mean": float(np.mean([int(g.depth.max()) for g in graphs])),
               "opendss_s_per_graph": opendss_s, "torch_version": torch.__version__, "models": {}}
    print(f"{len(paths)} test graphs, {buses:.1f} labeled buses and "
          f"{summary['mean_nodes_per_graph']:.0f} nodes per graph; OpenDSS {opendss_s:.2f} s per graph")

    for key, ckpt in MODELS.items():
        model, _ = load_checkpoint(REPO / ckpt)
        params = sum(p.numel() for p in model.parameters())
        ref = reference_predictions((REPO / ckpt).parent, names)
        res = {"checkpoint": ckpt, "parameters": params, "by_threads": {}}
        max_diff = 0.0
        for threads in (1, 4):
            torch.set_num_threads(threads)

            def run(path):
                """Load, collate and predict one graph; returns (graph, labeled preds, load_s, prep_s, pred_s)."""
                t0 = time.perf_counter()
                g = load_graph(path)
                t1 = time.perf_counter()
                batch = collate_trees([g])
                t2 = time.perf_counter()
                with torch.inference_mode():
                    pred = model(batch)[batch.label_mask]
                t3 = time.perf_counter()
                return g, pred, t1 - t0, t2 - t1, t3 - t2

            for p in paths[:10]:
                run(p)
            load_s, prep_s, pred_s = [], [], []
            for name, p in zip(names, paths):
                g, pred, a, b, c = run(p)
                load_s.append(a); prep_s.append(b); pred_s.append(c)
                nodes = torch.where(g.label_mask)[0].tolist()
                max_diff = max(max_diff, max(abs(float(v) - ref[(name, n)]) for v, n in zip(pred, nodes)))
            load, prep, pred = map(lambda v: float(np.mean(v)), (load_s, prep_s, pred_s))
            total, mem = load + prep + pred, prep + pred
            res["by_threads"][threads] = {
                "load_s_per_graph": load, "prepare_s_per_graph": prep, "predict_s_per_graph": pred,
                "predict_p95_s": float(np.percentile(pred_s, 95)),
                "total_with_loading_s": total, "total_in_memory_s": mem,
                "speedup_vs_opendss_with_loading": opendss_s / total,
                "speedup_vs_opendss_in_memory": opendss_s / mem}
            print(f"{key:20s} threads={threads}: load {load*1e3:5.1f} | prepare {prep*1e3:5.2f} | "
                  f"predict {pred*1e3:5.1f} ms -> {total*1e3:5.1f} ms/graph with loading "
                  f"({opendss_s/total:,.0f}x), {mem*1e3:5.1f} ms in memory ({opendss_s/mem:,.0f}x)")
        res["max_abs_diff_vs_predictions_kw"] = max_diff
        print(f"{'':20s} {params:,} parameters; max |timed - predictions.csv.gz| = {max_diff:.2e} kW")
        summary["models"][key] = res

    # Batched throughput (whole test sample at once, batch 32), the way a utility would screen many feeders.
    torch.set_num_threads(4)
    for key, ckpt in MODELS.items():
        model, _ = load_checkpoint(REPO / ckpt)
        batches = [collate_trees(graphs[i:i + 32]) for i in range(0, len(graphs), 32)]
        with torch.inference_mode():
            model(batches[0])
            t0 = time.perf_counter()
            for b in batches:
                model(b)
            dt = time.perf_counter() - t0
        summary["models"][key]["batched32_4threads_predict_s_per_graph"] = dt / len(graphs)
        print(f"{key:20s} batch 32, 4 threads, in memory: {dt / len(graphs) * 1e3:.2f} ms/graph "
              f"({opendss_s / (dt / len(graphs)):,.0f}x)")

    out = REPO / "runs" / "timing"
    out.mkdir(parents=True, exist_ok=True)
    (out / "sweepgnn_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"saved {out / 'sweepgnn_summary.json'}")


if __name__ == "__main__":
    main()
