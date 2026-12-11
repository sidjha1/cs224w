"""PyG view of the corpus and standard message-passing baselines.

``to_pyg`` turns a validated ``FeederGraph`` into a ``torch_geometric.data.Data``
with both directions of every tree edge:

    parent -> child   edge_attr = down_attr[child]   (is_reverse_message = 0)
    child  -> parent  edge_attr = up_attr[child]     (is_reverse_message = 1)

Features are standardized with train-split statistics (``fit_feature_stats``),
the same normalization SweepGNN uses. ``MPNN`` wraps GCN / GraphSAGE / GATv2 /
GINE with a shared encoder, residual blocks, and the same nonnegative kW head and
MAE objective as SweepGNN, so differences come from the message passing.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv, GCNConv, GINEConv, SAGEConv

from .evaluate import sample_id

KINDS = ("gcn", "sage", "gatv2", "gine")
USES_EDGE_ATTR = {"gcn": False, "sage": False, "gatv2": True, "gine": True}


IMPEDANCE_DIAGONAL = ("r_00_ohm", "r_11_ohm", "r_22_ohm", "x_00_ohm", "x_11_ohm", "x_22_ohm")


def impedance_magnitude(edge_attr, edge_features):
    """|z| per component from the mean of the per-phase self resistance/reactance (ohm).

    Transformers and switches carry no line matrices and get |z| = 0.
    """
    idx = [edge_features.index(name) for name in IMPEDANCE_DIAGONAL]
    r, x = edge_attr[:, idx[:3]].abs().mean(1), edge_attr[:, idx[3:]].abs().mean(1)
    return torch.sqrt(r**2 + x**2)


def to_pyg(graph, stats=None, keep_edge_attr=True, admittance_ref_ohm=None):
    """Convert one ``FeederGraph`` into a PyG ``Data`` with both directions of every tree edge.

    Args:
        graph: a ``FeederGraph`` from ``data.load_graph``.
        stats: train-split feature moments from ``data.fit_feature_stats``; ``None`` keeps
            raw features (what ``PyGSweepGNN`` expects, since it standardizes internally).
        keep_edge_attr: attach ``edge_attr`` (needed by GATv2 / GINE / SweepGNN).
        admittance_ref_ohm: if given, add ``edge_weight = 1 / (1 + |z| / ref)``: stronger
            coupling across low-impedance components (GCN's scalar edge weight).

    Returns:
        ``Data`` with ``x``, ``edge_index`` (parent->child edges first, then child->parent),
        optional ``edge_attr``/``edge_weight``, ``y`` (kW), ``label_mask``, ``depth``, a
        ``sample`` id for the prediction file, and ``feeder_id``.
    """
    child = torch.where(graph.parent_index >= 0)[0]
    parent = graph.parent_index[child]
    edge_index = torch.cat([torch.stack([parent, child]), torch.stack([child, parent])], 1)
    raw_edges = torch.cat([graph.down_attr[child], graph.up_attr[child]])
    extra = {}
    if admittance_ref_ohm is not None:
        z = impedance_magnitude(raw_edges, graph.schema["edge_features"])
        extra["edge_weight"] = (1 / (1 + z / admittance_ref_ohm)).float()
    x, edge_attr = graph.x, raw_edges
    if stats is not None:
        x = (x - stats["node_mean"]) / stats["node_std"]
        edge_attr = (edge_attr - stats["edge_mean"]) / stats["edge_std"]
    if keep_edge_attr:
        extra["edge_attr"] = edge_attr.float()
    return Data(x=x.float(), edge_index=edge_index.long(), y=graph.y.float(),
                label_mask=graph.label_mask.bool(), depth=graph.depth.long(),
                sample=sample_id(graph.path), feeder_id=graph.feeder_id, num_nodes=len(graph.x), **extra)


class MPNN(nn.Module):
    """encoder -> L x (conv + residual + LayerNorm) -> softplus kW head.

    Args:
        kind: one of ``KINDS`` (``gcn``, ``sage``, ``gatv2``, ``gine``); GATv2 and GINE
            consume encoded edge features, GCN can use a scalar ``edge_weight``.
        node_dim, edge_dim: input feature widths.
        hidden_dim: width of every hidden layer (must be divisible by ``heads`` for GATv2).
        layers: number of message-passing layers L (receptive field = L hops).
        dropout: dropout after each conv.
        heads: GATv2 attention heads (each of width ``hidden_dim // heads``).
        target_scale_kw: output scale; prediction = scale * softplus(readout).
    """

    def __init__(self, kind, node_dim, edge_dim, hidden_dim=64, layers=4, dropout=0.0,
                 heads=4, target_scale_kw=100.0):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        self.config = dict(kind=kind, node_dim=node_dim, edge_dim=edge_dim, hidden_dim=hidden_dim,
                           layers=layers, dropout=dropout, heads=heads, target_scale_kw=target_scale_kw)
        self.kind, self.dropout, self.target_scale_kw = kind, dropout, target_scale_kw
        self.encode = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.edge_encode = nn.Linear(edge_dim, hidden_dim) if USES_EDGE_ATTR[kind] else None
        self.convs, self.norms = nn.ModuleList(), nn.ModuleList()
        for _ in range(layers):
            if kind == "gcn":
                conv = GCNConv(hidden_dim, hidden_dim)
            elif kind == "sage":
                conv = SAGEConv(hidden_dim, hidden_dim)
            elif kind == "gatv2":
                conv = GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads, edge_dim=hidden_dim)
            else:
                conv = GINEConv(nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
                                              nn.Linear(hidden_dim, hidden_dim)), edge_dim=hidden_dim)
            self.convs.append(conv)
            self.norms.append(nn.LayerNorm(hidden_dim))
        self.readout = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))

    def forward(self, data):
        """kW prediction per node of a PyG ``Data``/``Batch`` (features already standardized by ``to_pyg``).

        Each of the L layers is conv -> SiLU -> dropout, added to the input (residual), then LayerNorm.
        After L layers a node has seen its L-hop neighbourhood only.
        """
        h = self.encode(data.x)
        e = self.edge_encode(data.edge_attr) if self.edge_encode is not None else None
        for conv, norm in zip(self.convs, self.norms):
            if e is not None:
                m = conv(h, data.edge_index, e)
            elif self.kind == "gcn" and getattr(data, "edge_weight", None) is not None:
                m = conv(h, data.edge_index, data.edge_weight)
            else:
                m = conv(h, data.edge_index)
            h = norm(h + F.dropout(F.silu(m), self.dropout, self.training))
        return self.target_scale_kw * F.softplus(self.readout(h).squeeze(-1))
