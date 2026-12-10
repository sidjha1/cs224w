"""SweepGNN: shared leaf-to-root and root-to-leaf MLP recurrences."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .data import TreeBatch


def mlp(input_dim, hidden_dim, output_dim, dropout, activate_output=True):
    """Two-layer MLP with SiLU: Linear -> SiLU -> Dropout -> Linear [-> SiLU]."""
    layers = [nn.Linear(input_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout),
              nn.Linear(hidden_dim, output_dim)]
    if activate_output:
        layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class SweepGNN(nn.Module):
    """One prediction in AC kW per node, in the input's original node order.

    u_v = phi_up([x_v, sum_c psi_up([u_c, e_cv])])
    d_v = phi_down([u_v, psi_down([d_parent, e_parent_v])])
    HC_v = target_scale_kw * softplus(readout([u_v, d_v]))

    Root downward context is a shared learned vector. The two sweeps have
    separate parameters, shared across all depths/feeders. Siblings at one depth
    are processed together. TreeBatch supplies separate edge directions so the
    exported is_reverse_message feature is respected.

    Ablations (defaults reproduce the model above exactly):
      sweeps="up"    upward sweep only; HC_v = readout(u_v). Each bus sees only its subtree.
      sweeps="down"  downward sweep only; u_v is replaced by a node encoder h_v = phi_node(x_v),
                     so d_v = phi_down([h_v, psi_down([d_parent, e])]). Each bus sees only its
                     path to the root.
      edge_features=False  the psi messages get no edge (impedance/rating) inputs.
      aggregation="mean"   mean instead of sum over children in the upward sweep.
    """

    SWEEPS = ("both", "up", "down")
    AGGREGATIONS = ("sum", "mean")

    def __init__(self, node_dim, edge_dim, hidden_dim=64, dropout=0.0, target_scale_kw=100.0,
                 sweeps="both", edge_features=True, aggregation="sum"):
        super().__init__()
        if min(node_dim, edge_dim, hidden_dim) <= 0 or target_scale_kw <= 0 or not 0 <= dropout < 1:
            raise ValueError("Invalid model dimensions, dropout, or target scale")
        if sweeps not in self.SWEEPS or aggregation not in self.AGGREGATIONS:
            raise ValueError(f"sweeps must be one of {self.SWEEPS}, aggregation one of {self.AGGREGATIONS}")
        self.config = dict(node_dim=node_dim, edge_dim=edge_dim, hidden_dim=hidden_dim,
                           dropout=dropout, target_scale_kw=target_scale_kw,
                           sweeps=sweeps, edge_features=bool(edge_features), aggregation=aggregation)
        self.hidden_dim = hidden_dim
        self.target_scale_kw = target_scale_kw
        self.sweeps, self.use_edges, self.aggregation = sweeps, bool(edge_features), aggregation
        message_edge_dim = edge_dim if self.use_edges else 0
        if sweeps in ("both", "up"):
            self.phi_up = mlp(node_dim + hidden_dim, hidden_dim, hidden_dim, dropout)
            self.psi_up = mlp(hidden_dim + message_edge_dim, hidden_dim, hidden_dim, dropout)
        if sweeps == "down":
            self.phi_node = mlp(node_dim, hidden_dim, hidden_dim, dropout)
        if sweeps in ("both", "down"):
            self.phi_down = mlp(2 * hidden_dim, hidden_dim, hidden_dim, dropout)
            self.psi_down = mlp(hidden_dim + message_edge_dim, hidden_dim, hidden_dim, dropout)
            self.root_context = nn.Parameter(torch.zeros(hidden_dim))
        states = 2 if sweeps == "both" else 1
        self.readout = mlp(states * hidden_dim, hidden_dim, 1, dropout, activate_output=False)
        # These buffers are fitted only on training data and saved with weights.
        self.register_buffer("node_mean", torch.zeros(node_dim))
        self.register_buffer("node_std", torch.ones(node_dim))
        self.register_buffer("edge_mean", torch.zeros(edge_dim))
        self.register_buffer("edge_std", torch.ones(edge_dim))

    @torch.no_grad()
    def set_feature_stats(self, stats):
        """Copy train-split feature means/stds (from ``fit_feature_stats``) into the model buffers."""
        for name in ("node_mean", "node_std", "edge_mean", "edge_std"):
            target = getattr(self, name)
            target.copy_(stats[name].to(target))

    def forward(self, graph: TreeBatch):
        """Hosting capacity in kW for every node of a TreeBatch, in the input node order.

        Upward sweep from the deepest level to the root, then downward sweep from the root to the
        leaves; each level is one batched MLP call over all of its nodes.
        """
        x = (graph.x - self.node_mean) / self.node_std
        if self.use_edges:
            edge_up = (graph.up_attr - self.edge_mean) / self.edge_std
            edge_down = (graph.down_attr - self.edge_mean) / self.edge_std
        else:
            edge_up = edge_down = x.new_zeros(len(x), 0)
        levels = graph.level_nodes
        states = []

        if self.sweeps in ("both", "up"):
            upward = [None] * len(levels)
            for depth in range(len(levels) - 1, -1, -1):
                nodes = levels[depth]
                aggregate = x.new_zeros(len(nodes), self.hidden_dim)
                if depth + 1 < len(levels):
                    children = levels[depth + 1]
                    messages = self.psi_up(torch.cat((upward[depth + 1], edge_up[children]), dim=-1))
                    aggregate = aggregate.index_add(0, graph.parent_slots[depth + 1], messages)
                    if self.aggregation == "mean":
                        counts = x.new_zeros(len(nodes)).index_add(
                            0, graph.parent_slots[depth + 1], x.new_ones(len(children)))
                        aggregate = aggregate / counts.clamp_min(1).unsqueeze(-1)
                upward[depth] = self.phi_up(torch.cat((x[nodes], aggregate), dim=-1))
            states.append(torch.cat(upward)[graph.restore_order])
        else:
            upward = [self.phi_node(x[nodes]) for nodes in levels]

        if self.sweeps in ("both", "down"):
            downward = []
            for depth, nodes in enumerate(levels):
                if depth == 0:
                    context = self.root_context.expand(len(nodes), -1)
                else:
                    parent_states = downward[depth - 1][graph.parent_slots[depth]]
                    context = self.psi_down(torch.cat((parent_states, edge_down[nodes]), dim=-1))
                downward.append(self.phi_down(torch.cat((upward[depth], context), dim=-1)))
            states.append(torch.cat(downward)[graph.restore_order])

        raw = self.readout(torch.cat(states, dim=-1)).squeeze(-1)
        return F.softplus(raw) * self.target_scale_kw


def load_checkpoint(path, device="cpu"):
    """Reconstruct a model with its fitted normalization; no optimizer required."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = SweepGNN(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval(), checkpoint
