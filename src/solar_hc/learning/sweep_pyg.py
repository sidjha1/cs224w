"""SweepGNN written with PyG ``MessagePassing`` layers.

This is the same model as :class:`solar_hc.learning.model.SweepGNN` (same equations, same
parameters, so the trained checkpoints load directly), expressed as PyG message passing on the
PyG graphs produced by :func:`solar_hc.learning.pyg.to_pyg`.

Why a schedule is needed
------------------------
A distribution feeder is a radial tree rooted at the substation. Power-flow solvers for radial
networks use a backward/forward sweep: aggregate loads from the leaves up to the substation,
then propagate voltages from the substation down to the leaves. SweepGNN mirrors this:

    upward   (leaves -> root):  u_v = phi_up([x_v, AGG_{c in children(v)} psi_up([u_c, e_cv])])
    downward (root -> leaves):  d_v = phi_down([u_v, psi_down([d_parent(v), e_parent(v),v])])
    readout:                    HC_v = target_scale_kw * softplus(readout([u_v, d_v]))

A standard PyG GNN layer updates every node at once from its neighbours' *previous* states, so L
layers only see L hops. Here a node must wait until its children (upward) or its parent (downward)
are final. We therefore call one ``MessagePassing`` layer once per tree depth, each time on the
bipartite edge set between two adjacent depth levels. One upward plus one downward sweep gives
every bus information from its whole subtree and its whole path to the substation, whatever the
depth (test feeders are about 44 levels deep on average; an 8-layer GCN sees 8 hops).

Edge directions
---------------
``to_pyg`` stores both directions of every tree edge. Direction is recovered from node depth:
an edge from depth d+1 to depth d points child -> parent (upward, its features are ``up_attr``),
an edge from depth d to depth d+1 points parent -> child (downward, ``down_attr``). This works
unchanged on a PyG ``Batch`` of many graphs.

Equivalence with the original implementation is checked in ``tests/test_sweep_pyg.py``.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import MessagePassing

from .model import SweepGNN, mlp


class SweepConv(MessagePassing):
    """One sweep step: every target node aggregates ``psi([h_source, e])`` over its incoming edges.

    Used bipartitely between two adjacent depth levels: sources are the nodes at one depth, targets
    the nodes at the next. Upward, a parent aggregates over its children (``aggr="sum"`` or
    ``"mean"``). Downward, each child receives exactly one message, from its parent.

    Args:
        psi: message MLP applied to ``[source state, edge features]``.
        aggr: PyG aggregation, ``"sum"`` or ``"mean"``.
    """

    def __init__(self, psi: nn.Module, aggr: str = "sum"):
        super().__init__(aggr=aggr, flow="source_to_target")
        self.psi = psi

    def forward(self, h_source, edge_index, edge_attr, num_targets):
        """Return one aggregated message per target node, shape ``(num_targets, hidden)``.

        Args:
            h_source: states of the source level, shape ``(num_sources, hidden)``.
            edge_index: ``(2, E)`` local indices, row 0 into the source level, row 1 into the target level.
            edge_attr: ``(E, edge_dim)`` standardized edge features (width 0 when edge features are off).
            num_targets: number of nodes in the target level (targets with no edges get zeros).
        """
        return self.propagate(edge_index, h=h_source, edge_attr=edge_attr,
                              size=(h_source.size(0), num_targets))

    def message(self, h_j, edge_attr):
        """Message along one edge: ``psi`` of the source state concatenated with the edge features."""
        return self.psi(torch.cat((h_j, edge_attr), dim=-1))


@dataclass
class LevelSchedule:
    """Per-depth bookkeeping for the sweeps, computed once per (batched) graph.

    Attributes:
        levels: ``levels[d]`` holds the global node ids at depth ``d``.
        up_edges: ``up_edges[d]`` = (local edge_index child@d+1 -> parent@d, global edge ids), or None at the deepest level.
        down_edges: ``down_edges[d]`` = (local edge_index parent@d-1 -> child@d, global edge ids), or None at the root level.
        restore_order: permutation that maps level-concatenated node states back to the original node order.
    """
    levels: list
    up_edges: list
    down_edges: list
    restore_order: torch.Tensor


def level_schedule(edge_index: torch.Tensor, depth: torch.Tensor) -> LevelSchedule:
    """Group nodes by depth and edges by the pair of levels they connect.

    ``local[v]`` is node v's position inside its own level, so each sweep step works on small
    per-level tensors instead of copying an N x hidden state for all nodes at every depth.
    """
    max_depth = int(depth.max())
    levels = [torch.where(depth == d)[0] for d in range(max_depth + 1)]
    local = torch.empty_like(depth)
    for nodes in levels:
        local[nodes] = torch.arange(len(nodes), device=depth.device)
    src, dst = edge_index
    src_depth, dst_depth = depth[src], depth[dst]
    upward = src_depth == dst_depth + 1      # child -> parent
    downward = dst_depth == src_depth + 1    # parent -> child
    up_edges, down_edges = [], []
    for d in range(max_depth + 1):
        ids = torch.where(upward & (dst_depth == d))[0] if d < max_depth else None
        up_edges.append(None if ids is None else (torch.stack((local[src[ids]], local[dst[ids]])), ids))
        ids = torch.where(downward & (dst_depth == d))[0] if d > 0 else None
        down_edges.append(None if ids is None else (torch.stack((local[src[ids]], local[dst[ids]])), ids))
    return LevelSchedule(levels, up_edges, down_edges, torch.argsort(torch.cat(levels)))


class PyGSweepGNN(nn.Module):
    """SweepGNN on PyG ``Data``/``Batch`` objects, built from two :class:`SweepConv` layers.

    Takes *raw* (unstandardized) features, i.e. ``to_pyg(graph, stats=None)``, and standardizes them
    with its own train-split buffers, exactly as the original model does. Returns one nonnegative
    hosting-capacity prediction in kW per node, in the input's node order.

    The constructor arguments and ablations are those of :class:`SweepGNN`:
    ``sweeps`` in {"both", "up", "down"}, ``edge_features``, ``aggregation`` in {"sum", "mean"}.
    """

    def __init__(self, node_dim, edge_dim, hidden_dim=64, dropout=0.0, target_scale_kw=100.0,
                 sweeps="both", edge_features=True, aggregation="sum"):
        super().__init__()
        if sweeps not in SweepGNN.SWEEPS or aggregation not in SweepGNN.AGGREGATIONS:
            raise ValueError(f"sweeps must be one of {SweepGNN.SWEEPS}, aggregation one of {SweepGNN.AGGREGATIONS}")
        self.config = dict(node_dim=node_dim, edge_dim=edge_dim, hidden_dim=hidden_dim, dropout=dropout,
                           target_scale_kw=target_scale_kw, sweeps=sweeps,
                           edge_features=bool(edge_features), aggregation=aggregation)
        self.hidden_dim, self.target_scale_kw = hidden_dim, target_scale_kw
        self.sweeps, self.use_edges = sweeps, bool(edge_features)
        message_edge_dim = edge_dim if self.use_edges else 0
        if sweeps in ("both", "up"):
            # Upward: phi_up updates a node from its features and the aggregate over its children.
            self.phi_up = mlp(node_dim + hidden_dim, hidden_dim, hidden_dim, dropout)
            self.up_conv = SweepConv(mlp(hidden_dim + message_edge_dim, hidden_dim, hidden_dim, dropout), aggregation)
        if sweeps == "down":
            # Down-only ablation: a per-node encoder replaces the upward state.
            self.phi_node = mlp(node_dim, hidden_dim, hidden_dim, dropout)
        if sweeps in ("both", "down"):
            # Downward: each node combines its upward state with one message from its parent.
            self.phi_down = mlp(2 * hidden_dim, hidden_dim, hidden_dim, dropout)
            self.down_conv = SweepConv(mlp(hidden_dim + message_edge_dim, hidden_dim, hidden_dim, dropout), "sum")
            self.root_context = nn.Parameter(torch.zeros(hidden_dim))  # the substation has no parent
        states = 2 if sweeps == "both" else 1
        self.readout = mlp(states * hidden_dim, hidden_dim, 1, dropout, activate_output=False)
        # Train-split feature statistics, saved with the weights.
        self.register_buffer("node_mean", torch.zeros(node_dim))
        self.register_buffer("node_std", torch.ones(node_dim))
        self.register_buffer("edge_mean", torch.zeros(edge_dim))
        self.register_buffer("edge_std", torch.ones(edge_dim))

    # Parameter names of the original SweepGNN -> names here (the message MLPs live inside the convs).
    _RENAMES = (("psi_up.", "up_conv.psi."), ("psi_down.", "down_conv.psi."))

    @classmethod
    def from_sweepgnn_state(cls, model_config, state_dict):
        """Build the PyG model from an original SweepGNN config and state dict (e.g. a ``best.pt``)."""
        model = cls(**model_config)
        renamed = {}
        for key, value in state_dict.items():
            for old, new in cls._RENAMES:
                if key.startswith(old):
                    key = new + key[len(old):]
            renamed[key] = value
        model.load_state_dict(renamed)
        return model

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        """Load a checkpoint written by ``solar_hc.learning.train`` into the PyG model (eval mode)."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        return cls.from_sweepgnn_state(checkpoint["model_config"], checkpoint["model_state"]).to(device).eval()

    def forward(self, data):
        """Predict hosting capacity (kW) for every node of a PyG ``Data`` or ``Batch``.

        ``data`` needs ``x``, ``edge_index``, ``edge_attr`` (raw features, both edge directions)
        and ``depth``, as produced by ``to_pyg(graph, stats=None)``.
        """
        x = (data.x - self.node_mean) / self.node_std
        e = ((data.edge_attr - self.edge_mean) / self.edge_std if self.use_edges
             else x.new_zeros(data.edge_index.size(1), 0))
        sched = level_schedule(data.edge_index, data.depth)
        levels, states = sched.levels, []

        # Upward sweep, deepest level first: children are final before their parent is updated.
        if self.sweeps in ("both", "up"):
            upward = [None] * len(levels)
            for d in range(len(levels) - 1, -1, -1):
                nodes = levels[d]
                if sched.up_edges[d] is None:     # leaves at the deepest level have no children
                    aggregate = x.new_zeros(len(nodes), self.hidden_dim)
                else:
                    local_edges, ids = sched.up_edges[d]
                    aggregate = self.up_conv(upward[d + 1], local_edges, e[ids], len(nodes))
                upward[d] = self.phi_up(torch.cat((x[nodes], aggregate), dim=-1))
            states.append(torch.cat(upward)[sched.restore_order])
        else:
            upward = [self.phi_node(x[nodes]) for nodes in levels]

        # Downward sweep, root first: a node's parent is final before the node is updated.
        if self.sweeps in ("both", "down"):
            downward = []
            for d, nodes in enumerate(levels):
                if d == 0:
                    context = self.root_context.expand(len(nodes), -1)
                else:
                    local_edges, ids = sched.down_edges[d]
                    context = self.down_conv(downward[d - 1], local_edges, e[ids], len(nodes))
                downward.append(self.phi_down(torch.cat((upward[d], context), dim=-1)))
            states.append(torch.cat(downward)[sched.restore_order])

        raw = self.readout(torch.cat(states, dim=-1)).squeeze(-1)
        return F.softplus(raw) * self.target_scale_kw  # nonnegative kW, scaled to the typical label size
