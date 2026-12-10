"""The PyG MessagePassing SweepGNN must reproduce the original SweepGNN exactly."""
from pathlib import Path

import pytest
import torch

pytest.importorskip("torch_geometric")
from torch_geometric.data import Batch

from solar_hc.learning.data import FeederGraph, collate_trees, load_graph
from solar_hc.learning.model import SweepGNN, load_checkpoint
from solar_hc.learning.pyg import to_pyg
from solar_hc.learning.sweep_pyg import PyGSweepGNN, level_schedule

REPO = Path(__file__).resolve().parents[1]
VARIANTS = [dict(), dict(sweeps="up"), dict(sweeps="down"), dict(edge_features=False), dict(aggregation="mean")]


def random_tree(n, seed, node_dim=3, edge_dim=2):
    """Random rooted tree with shuffled node ids (parents do not always come before children)."""
    g = torch.Generator().manual_seed(seed)
    parent_in_order = torch.tensor([-1] + [int(torch.randint(0, i, (1,), generator=g)) for i in range(1, n)])
    perm = torch.randperm(n, generator=g)          # new id of node i is perm[i]
    parent = torch.empty(n, dtype=torch.long)
    parent[perm] = torch.where(parent_in_order >= 0, perm[parent_in_order.clamp_min(0)], -1)
    depth = torch.zeros(n, dtype=torch.long)
    for _ in range(n):                              # relax until depths are consistent
        depth = torch.where(parent >= 0, depth[parent.clamp_min(0)] + 1, 0)
    return FeederGraph(x=torch.randn(n, node_dim, generator=g), y=torch.rand(n, generator=g) * 100,
                       label_mask=torch.ones(n, dtype=torch.bool), parent_index=parent, depth=depth,
                       down_attr=torch.randn(n, edge_dim, generator=g), up_attr=torch.randn(n, edge_dim, generator=g),
                       feeder_id=f"F{seed}", path=f"/x/samples/F{seed}/b/s/graph.pt", schema={})


def pair(**variant):
    """An original model with random weights and nonzero feature stats, and its PyG copy."""
    torch.manual_seed(0)
    original = SweepGNN(node_dim=3, edge_dim=2, hidden_dim=8, **variant)
    original.set_feature_stats({"node_mean": torch.randn(3), "node_std": torch.rand(3) + 0.5,
                                "edge_mean": torch.randn(2), "edge_std": torch.rand(2) + 0.5})
    pyg = PyGSweepGNN.from_sweepgnn_state(original.config, original.state_dict())
    return original.eval(), pyg.eval()


@pytest.mark.parametrize("variant", VARIANTS)
def test_matches_original_on_a_batch_of_random_trees(variant):
    original, pyg = pair(**variant)
    graphs = [random_tree(n, seed) for seed, n in enumerate((1, 2, 7, 30, 64))]
    expected = original(collate_trees(graphs))
    got = pyg(Batch.from_data_list([to_pyg(g, stats=None) for g in graphs]))
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("variant", VARIANTS)
def test_gradients_match_original(variant):
    original, pyg = pair(**variant)
    graphs = [random_tree(n, seed) for seed, n in enumerate((12, 25))]
    original(collate_trees(graphs)).sum().backward()
    pyg(Batch.from_data_list([to_pyg(g, stats=None) for g in graphs])).sum().backward()
    grads = {k: p.grad for k, p in pyg.named_parameters()}
    for key, p in original.named_parameters():
        for old, new in PyGSweepGNN._RENAMES:
            key = new + key[len(old):] if key.startswith(old) else key
        torch.testing.assert_close(grads[key], p.grad, rtol=1e-4, atol=1e-5)


def test_schedule_groups_edges_by_adjacent_levels():
    d = to_pyg(random_tree(20, 3), stats=None)
    sched = level_schedule(d.edge_index, d.depth)
    assert sum(len(v) for v in sched.levels) == 20
    n_up = sum(len(x[1]) for x in sched.up_edges if x is not None)
    n_down = sum(len(x[1]) for x in sched.down_edges if x is not None)
    assert n_up == n_down == 19                    # every tree edge once in each direction


CHECKPOINTS = ["runs/release/sweepgnn_main_final/main_s0/best.pt",
               "runs/release/sweepgnn_down_final/down_only_s0/best.pt"]
GRAPHS = REPO / "data" / "training-corpus-2026-12-09" / "samples"


@pytest.mark.parametrize("checkpoint", CHECKPOINTS)
def test_trained_checkpoint_gives_the_same_predictions(checkpoint):
    """The reported results were produced by the original model; the PyG version reproduces them."""
    path = REPO / checkpoint
    graph_paths = sorted(GRAPHS.glob("*/*/*/graph.pt"))[:8] if GRAPHS.exists() else []
    if not path.exists() or not graph_paths:
        pytest.skip("trained checkpoint or release dataset not available locally")
    original, _ = load_checkpoint(path)
    pyg = PyGSweepGNN.from_checkpoint(path)
    graphs = [load_graph(p) for p in graph_paths]
    with torch.no_grad():
        expected = original(collate_trees(graphs))
        got = pyg(Batch.from_data_list([to_pyg(g, stats=None) for g in graphs]))
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-3)   # kW
