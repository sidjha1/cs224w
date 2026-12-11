"""Time inference of every GNN in the report on the same 200 test graphs, in one process.

    PYTHONPATH=src .venv/bin/python scripts/time_gnns.py [--sweepgnn-runs runs/release]
Writes docs/figures/data/timing_gnns.json and prints a table.

Protocol (same as scripts/time_prepare.py / time_sweepgnn.py): 200 random test graphs (seed 0),
10 warm-up graphs, CPU, one graph at a time, 1 and 4 threads, plus batches of 32 graphs on
4 threads with the graphs already in memory.
  load    = torch.load + checks (data.load_graph)
  prepare = conversion to the model's input (to_pyg for PyG models, collate_trees for SweepGNN)
  predict = forward pass
Inference time does not depend on the weight values, so the PyG baselines are timed with randomly
initialized weights at the reported architectures (no checkpoints are needed): GCN 8 layers with
admittance edge weights, GraphSAGE 8 layers, GATv2 16 layers (4 heads), GINE 16 layers, hidden 64.
SweepGNN uses its trained checkpoints when available.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

from solar_hc.learning.data import collate_trees, load_graph
from solar_hc.learning.evaluate import DEFAULT_DATASET, load_index, sample_id
from solar_hc.learning.model import SweepGNN, load_checkpoint
from solar_hc.learning.pyg import MPNN, to_pyg

REPO = Path(__file__).resolve().parents[1]
PYG_MODELS = {"gcn-l8": ("gcn", 8), "sage-l8": ("sage", 8), "gatv2-l16": ("gatv2", 16), "gine-l16": ("gine", 16)}


def main():
    """Build every model, time load / prepare / predict per graph at 1 and 4 threads, then batched."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--sweepgnn-runs", default=str(REPO / "runs" / "release"),
                        help="folder with sweepgnn_main_final/ and sweepgnn_down_final/ (random weights if absent)")
    parser.add_argument("--out", default=str(REPO / "docs" / "figures" / "data" / "timing_gnns.json"))
    args = parser.parse_args()

    index = load_index(args.dataset)
    test = [i for i, m in enumerate(index.meta) if m["split"] == "test"]
    pick = sorted(np.random.default_rng(args.seed).choice(test, min(args.n, len(test)), replace=False).tolist())
    names = [index.samples[i] for i in pick]
    paths = [index.root / "samples" / s / "graph.pt" for s in names]
    manifest = json.loads((index.root / "dataset_manifest.json").read_text())["samples"]
    opendss = {sample_id(e["graph_path"]): e["search_seconds"] for e in manifest}
    opendss_s = float(np.mean([opendss[s] for s in names]))

    graphs = [load_graph(p) for p in paths]
    schema = graphs[0].schema
    node_dim, edge_dim = len(schema["node_features"]), len(schema["edge_features"])
    # Standardization costs the same whatever the statistics are; identity stats keep this self-contained.
    stats = dict(node_mean=torch.zeros(node_dim), node_std=torch.ones(node_dim),
                 edge_mean=torch.zeros(edge_dim), edge_std=torch.ones(edge_dim))

    models = {}
    torch.manual_seed(0)
    for key, (kind, layers) in PYG_MODELS.items():
        model = MPNN(kind, node_dim, edge_dim, hidden_dim=64, layers=layers).eval()
        admittance = 1.0 if kind == "gcn" else None
        keep_edges = kind in ("gatv2", "gine")
        models[key] = (model, lambda g, a=admittance, k=keep_edges: to_pyg(g, stats, k, a), Batch.from_data_list)
    for key, sub in (("sweepgnn", "sweepgnn_main_final/main_s0"), ("sweepgnn-down-only", "sweepgnn_down_final/down_only_s0")):
        ckpt = Path(args.sweepgnn_runs) / sub / "best.pt"
        if ckpt.exists():
            model, _ = load_checkpoint(ckpt)
        else:
            model = SweepGNN(node_dim, edge_dim, sweeps="down" if "down" in key else "both").eval()
        models[key] = (model, lambda g: collate_trees([g]), collate_trees)

    summary = {"graphs": len(paths), "mean_labeled_buses_per_graph": float(np.mean([int(g.label_mask.sum()) for g in graphs])),
               "mean_nodes_per_graph": float(np.mean([len(g.x) for g in graphs])),
               "opendss_s_per_graph": opendss_s, "torch_version": torch.__version__, "models": {}}
    print(f"{len(paths)} test graphs, {summary['mean_nodes_per_graph']:.0f} nodes each; OpenDSS {opendss_s:.2f} s per graph")
    print(f"{'model':20s} {'params':>8s} {'thr':>3s} {'load':>6s} {'prep':>6s} {'pred':>6s} {'total ms':>9s} {'speedup':>8s}")
    for key, (model, prepare, batcher) in models.items():
        res = {"parameters": sum(p.numel() for p in model.parameters()), "by_threads": {}}
        for threads in (1, 4):
            torch.set_num_threads(threads)

            def run(path):
                """Seconds spent on (load, prepare, predict) for one graph file."""
                t0 = time.perf_counter()
                g = load_graph(path)
                t1 = time.perf_counter()
                x = prepare(g)
                t2 = time.perf_counter()
                with torch.inference_mode():
                    model(x)
                return t1 - t0, t2 - t1, time.perf_counter() - t2

            for p in paths[:10]:
                run(p)
            load_s, prep_s, pred_s = map(lambda v: float(np.mean(v)), zip(*[run(p) for p in paths]))
            total = load_s + prep_s + pred_s
            res["by_threads"][threads] = {"load_s_per_graph": load_s, "prepare_s_per_graph": prep_s,
                                          "predict_s_per_graph": pred_s, "total_with_loading_s": total,
                                          "total_in_memory_s": prep_s + pred_s,
                                          "speedup_vs_opendss_with_loading": opendss_s / total}
            print(f"{key:20s} {res['parameters']:8,d} {threads:3d} {load_s*1e3:6.2f} {prep_s*1e3:6.2f} {pred_s*1e3:6.2f} "
                  f"{total*1e3:9.2f} {opendss_s/total:7,.0f}x")
        torch.set_num_threads(4)
        inputs = [prepare(g) for g in graphs]
        if batcher is collate_trees:
            batches = [collate_trees(graphs[i:i + 32]) for i in range(0, len(graphs), 32)]
        else:
            batches = [Batch.from_data_list(inputs[i:i + 32]) for i in range(0, len(inputs), 32)]
        with torch.inference_mode():
            model(batches[0])
            t0 = time.perf_counter()
            for b in batches:
                model(b)
            per_graph = (time.perf_counter() - t0) / len(graphs)
        res["batched32_4threads_predict_s_per_graph"] = per_graph
        print(f"{key:20s} {'':8s}  b32 {'':6s} {'':6s} {per_graph*1e3:6.2f} {'(in memory)':>9s} {opendss_s/per_graph:7,.0f}x")
        summary["models"][key] = res

    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
