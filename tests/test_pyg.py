import pytest
import torch

pytest.importorskip("torch_geometric")
from torch_geometric.data import Batch

from solar_hc.learning.data import FeederGraph
from solar_hc.learning.pyg import KINDS, MPNN, to_pyg


def toy_graph():
    #   0 -> 1 -> 3
    #   0 -> 2
    parent = torch.tensor([-1, 0, 0, 1])
    down = torch.tensor([[0.0, 0], [1, 0], [2, 0], [3, 0]])
    up = torch.tensor([[0.0, 1], [1, 1], [2, 1], [3, 1]])
    return FeederGraph(x=torch.arange(12.0).view(4, 3), y=torch.tensor([0.0, 5, 6, 7]),
                       label_mask=torch.tensor([False, True, True, True]), parent_index=parent,
                       depth=torch.tensor([0, 1, 1, 2]), down_attr=down, up_attr=up, feeder_id="F",
                       path="/x/samples/F/base_timeseries/season1_hour9/graph.pt", schema={})


def test_both_directions_with_direction_specific_attributes():
    d = to_pyg(toy_graph())
    edges = {tuple(e.tolist()): a.tolist() for e, a in zip(d.edge_index.t(), d.edge_attr)}
    assert edges == {(0, 1): [1, 0], (0, 2): [2, 0], (1, 3): [3, 0],
                     (1, 0): [1, 1], (2, 0): [2, 1], (3, 1): [3, 1]}
    assert d.sample == "F/base_timeseries/season1_hour9" and d.num_nodes == 4


def test_standardization_uses_given_stats():
    stats = dict(node_mean=torch.ones(3), node_std=2 * torch.ones(3),
                 edge_mean=torch.zeros(2), edge_std=torch.ones(2))
    d = to_pyg(toy_graph(), stats)
    assert torch.allclose(d.x, (toy_graph().x - 1) / 2)


@pytest.mark.parametrize("kind", KINDS)
def test_models_give_one_nonnegative_prediction_per_node(kind):
    batch = Batch.from_data_list([to_pyg(toy_graph()), to_pyg(toy_graph())])
    out = MPNN(kind, node_dim=3, edge_dim=2, hidden_dim=8, layers=2, heads=2)(batch)
    assert out.shape == (8,) and (out >= 0).all()
    out.sum().backward()
