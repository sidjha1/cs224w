"""Time graph loading + feature building on a sample of test graphs (PyTorch side).

    .venv/bin/python scripts/time_prepare.py --n 200
Then run scripts/time_predict.py (LightGBM side) as a separate process.
"""
import argparse
import json
import time

import numpy as np
import torch

from solar_hc.learning.evaluate import DEFAULT_DATASET, REPO, load_index, sample_id
from solar_hc.learning.lgbm_baseline import graph_features


def main():
    """Sample test graphs, time loading and LightGBM feature building, save runs/timing/features.npz."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    index = load_index(DEFAULT_DATASET)
    test = [i for i, m in enumerate(index.meta) if m["split"] == "test"]
    rng = np.random.default_rng(args.seed)
    pick = sorted(rng.choice(test, min(args.n, len(test)), replace=False).tolist())

    manifest = json.loads((index.root / "dataset_manifest.json").read_text())["samples"]
    opendss = {sample_id(e["graph_path"]): e["search_seconds"] for e in manifest}
    schema = json.loads((index.root / "samples" / index.samples[0] / "feature_schema.json").read_text())
    nf = {k: i for i, k in enumerate(schema["node_features"])}
    ef = {k: i for i, k in enumerate(schema["edge_features"])}
    paths = [index.root / "samples" / index.samples[i] / "graph.pt" for i in pick]

    def run_once(path):
        """Load one graph and build features for its labeled buses; returns (X, n_nodes, load_s, feat_s)."""
        t0 = time.perf_counter()
        data = torch.load(path, map_location="cpu", weights_only=True)
        t1 = time.perf_counter()
        feats = graph_features(data, nf, ef)
        nodes = torch.where(data["label_mask"].bool())[0].numpy()
        X = feats[nodes].astype(np.float32)
        t2 = time.perf_counter()
        return X, len(data["x"]), t1 - t0, t2 - t1

    for path in paths[:10]:      # warm-up, not timed
        run_once(path)
    Xs, n_nodes, load_s, feat_s = [], [], [], []
    for path in paths:
        X, n, a, b = run_once(path)
        Xs.append(X); n_nodes.append(n); load_s.append(a); feat_s.append(b)

    out = REPO / "runs" / "timing"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "features.npz", X=np.concatenate(Xs), counts=np.array([len(x) for x in Xs]),
                        n_nodes=np.array(n_nodes), load_s=np.array(load_s), feat_s=np.array(feat_s),
                        opendss_s=np.array([opendss[index.samples[i]] for i in pick]))
    print(f"{len(paths)} test graphs, {sum(len(x) for x in Xs)} labeled buses")
    print(f"mean load {np.mean(load_s) * 1000:.1f} ms, mean features {np.mean(feat_s) * 1000:.1f} ms per graph")
    print(f"mean OpenDSS search on the same graphs: {np.mean([opendss[index.samples[i]] for i in pick]):.2f} s per graph")


if __name__ == "__main__":
    main()
