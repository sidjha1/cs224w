import pytest
import torch

from solar_hc.learning.data import FeederGraph, collate_trees
from solar_hc.learning.model import SweepGNN, load_checkpoint
from solar_hc.learning.train import load_config, parse_overrides


def chain_and_branch():
    #   0 -> 1 -> 3 -> 4
    #   0 -> 2
    parent = torch.tensor([-1, 0, 0, 1, 3])
    depth = torch.tensor([0, 1, 1, 2, 3])
    torch.manual_seed(0)
    return FeederGraph(x=torch.randn(5, 3), y=torch.ones(5), label_mask=torch.ones(5, dtype=torch.bool),
                       parent_index=parent, depth=depth, down_attr=torch.randn(5, 2), up_attr=torch.randn(5, 2),
                       feeder_id="F", path="/x/samples/F/b/s/graph.pt", schema={})


def predict(model, graph):
    torch.manual_seed(1)
    return model(collate_trees([graph]))


def perturbed(graph, node=None, edges=False):
    g = FeederGraph(**{k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in vars(graph).items()})
    if node is not None:
        g.x[node] += 10
    if edges:
        g.down_attr += 10
        g.up_attr += 10
    return g


def model(**kwargs):
    torch.manual_seed(0)
    return SweepGNN(node_dim=3, edge_dim=2, hidden_dim=8, **kwargs).eval()


@pytest.mark.parametrize("variant", [dict(), dict(sweeps="up"), dict(sweeps="down"),
                                     dict(edge_features=False), dict(aggregation="mean")])
def test_every_variant_predicts_nonnegative_kw_and_trains(variant):
    m = model(**variant).train()
    out = m(collate_trees([chain_and_branch(), chain_and_branch()]))
    assert out.shape == (10,) and (out >= 0).all()
    out.sum().backward()
    assert all(p.grad is not None for p in m.parameters())


def leaf_gradient(m, g):
    """d prediction[deepest leaf] / d x, in float64 (untrained signals decay fast with distance)."""
    m = m.double()
    batch = collate_trees([g])
    batch.x, batch.down_attr, batch.up_attr = batch.x.double(), batch.down_attr.double(), batch.up_attr.double()
    batch.x.requires_grad_(True)
    m(batch)[4].backward()
    return batch.x.grad.abs().sum(1)


def test_full_model_sees_the_whole_tree():
    # Node 2 is in another branch: its only path to leaf 4 is up to the root and back down.
    assert (leaf_gradient(model(), chain_and_branch()) > 0).all()
    assert leaf_gradient(model(sweeps="up"), chain_and_branch())[:4].eq(0).all()      # leaf sees only itself
    assert leaf_gradient(model(sweeps="down"), chain_and_branch())[2].eq(0)            # not on its root path


def test_upward_only_sees_only_the_subtree():
    g, m = chain_and_branch(), model(sweeps="up")
    base = predict(m, g)
    changed = predict(m, perturbed(g, node=0))  # root
    assert torch.allclose(base[1:], changed[1:]) and not torch.allclose(base[0], changed[0])


def test_downward_only_sees_only_the_root_path():
    g, m = chain_and_branch(), model(sweeps="down")
    base = predict(m, g)
    changed = predict(m, perturbed(g, node=4))  # deepest leaf
    assert torch.allclose(base[:4], changed[:4]) and not torch.allclose(base[4], changed[4])


def test_no_edge_features_ignores_edges():
    g = chain_and_branch()
    assert torch.allclose(predict(model(edge_features=False), g),
                          predict(model(edge_features=False), perturbed(g, edges=True)))
    assert not torch.allclose(predict(model(), g), predict(model(), perturbed(g, edges=True)))


def test_mean_aggregation_differs_from_sum_only_with_several_children():
    g = chain_and_branch()
    s, m = predict(model(), g), predict(model(aggregation="mean"), g)
    assert torch.allclose(s[3:], m[3:])          # nodes 3, 4 have at most one child
    assert not torch.allclose(s[0], m[0])        # root has two children


def test_old_checkpoints_still_load(tmp_path):
    m = model()
    old_config = {k: v for k, v in m.config.items() if k not in ("sweeps", "edge_features", "aggregation")}
    torch.save({"model_config": old_config, "model_state": m.state_dict()}, tmp_path / "old.pt")
    loaded, _ = load_checkpoint(tmp_path / "old.pt")
    g = chain_and_branch()
    assert torch.allclose(predict(loaded, g), predict(m, g))


def test_overrides_parse_json_and_apply(tmp_path):
    assert parse_overrides(["batch_size=32", "edge_features=false", "sweeps=up", "dropout=0.1"]) == \
        {"batch_size": 32, "edge_features": False, "sweeps": "up", "dropout": 0.1}
    cfg = tmp_path / "c.json"
    cfg.write_text('{"graphs": [], "split_file": "s.json", "output_dir": "o", "epochs": 1, "batch_size": 4,'
                   ' "hidden_dim": 8, "learning_rate": 0.001, "weight_decay": 0, "gradient_clip_norm": 1,'
                   ' "patience": null, "pv_request_sizes_kw": [5]}')
    c = load_config(cfg, overrides={"batch_size": 32, "sweeps": "down", "loss": "log_l1"})
    assert c["batch_size"] == 32 and c["sweeps"] == "down" and c["aggregation"] == "sum" and c["loss"] == "log_l1"
    assert load_config(cfg)["loss"] == "l1"  # default unchanged
    with pytest.raises(ValueError, match="loss"):
        load_config(cfg, overrides={"loss": "mse"})
