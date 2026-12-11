"""Figure: one real feeder snapshot from the release dataset, as the GNN sees it.

    .venv/bin/python scripts/make_graph_figure.py [--feeder AUS_P5U_p5uhs1_1247--p5udt6240]
Writes docs/figures/fig0_sample_graph.{png,pdf}.

(a) the whole feeder as a rooted tree (substation at the top, y = depth), customer meters colored
    by their hosting-capacity label (log scale), edges colored by component type;
(b) a zoom on one distribution transformer and the customers behind it, with the actual node and
    edge features of one meter and one edge, and the label.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[1]
DATASET = REPO / "data" / "training-corpus-2026-12-09" / "samples"
OUT = REPO / "docs" / "figures"

INK, INK2, GRID = "#191919", "#666666", "#c2c2c2"
EDGE_COLORS = {"line": "#9a9a9a", "switch": "#6a4ce2", "transformer": "#f47230"}
# Sequential blue ramp (light -> dark), starting at a step that stays visible on white.
HC_CMAP = LinearSegmentedColormap.from_list(
    "hc", ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e", "#08264f"])


def load(feeder, snapshot):
    """Load one snapshot's graph.pt (dict of tensors) and its feature_schema.json."""
    d = torch.load(DATASET / feeder / snapshot / "graph.pt", weights_only=True)
    import json
    schema = json.loads((DATASET / feeder / snapshot / "feature_schema.json").read_text())
    return d, schema


def node_types(x, nf):
    """Per-node display type from the one-hot role flags in the node feature matrix `x`."""
    t = np.full(len(x), "junction", dtype=object)
    t[x[:, nf["is_transformer_terminal"]] > 0] = "transformer terminal"
    t[x[:, nf["is_load"]] > 0] = "customer meter"
    t[x[:, nf["is_root"]] > 0] = "substation"
    return t


def tidy_layout(parent, depth):
    """Leaves get consecutive x in DFS order, parents sit at the mean of their children; y = depth."""
    n = len(parent)
    children = [[] for _ in range(n)]
    for v in range(n):
        if parent[v] >= 0:
            children[parent[v]].append(v)
    size = np.ones(n, int)
    for v in sorted(range(n), key=lambda v: -depth[v]):
        if parent[v] >= 0:
            size[parent[v]] += size[v]
    for c in children:
        c.sort(key=lambda v: size[v])     # small branches first, so short branches sit together
    x = np.zeros(n)
    counter = [0]
    root = int(np.where(parent < 0)[0][0])

    def place(v):
        """Post-order DFS assigning x positions (recursive; feeders can be deep, hence the limit below)."""
        if not children[v]:
            x[v] = counter[0]
            counter[0] += 1
            return
        for c in children[v]:
            place(c)
        x[v] = np.mean([x[c] for c in children[v]])

    import sys
    sys.setrecursionlimit(10000)
    place(root)
    return x, depth.astype(float), children


def edge_kind(attr, ef):
    """'transformer', 'switch' or 'line' from an edge's feature vector."""
    if attr[ef["is_transformer"]] > 0:
        return "transformer"
    if attr[ef["is_switch"]] > 0:
        return "switch"
    return "line"


def main():
    """Lay out the feeder, pick the zoom subgraph, draw both panels and save the figure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--feeder", default="AUS_P5U_p5uhs1_1247--p5udt6240")
    parser.add_argument("--snapshot", default="base_timeseries/season2_hour12")
    args = parser.parse_args()
    d, schema = load(args.feeder, args.snapshot)
    nf = {k: i for i, k in enumerate(schema["node_features"])}
    ef = {k: i for i, k in enumerate(schema["edge_features"])}
    X, y, mask = d["x"].numpy(), d["y"].numpy(), d["label_mask"].numpy().astype(bool)
    parent, depth = d["parent_index"].numpy(), d["depth"].numpy()
    ei, ea, direction = d["edge_index"].numpy(), d["edge_attr"].numpy(), d["edge_direction"].numpy()
    n = len(X)
    types = node_types(X, nf)
    # Incoming (parent -> child) edge features, indexed by child.
    down = np.zeros((n, ea.shape[1]))
    sel = direction == 1
    down[ei[1, sel]] = ea[sel]
    kinds = np.array(["" if parent[v] < 0 else edge_kind(down[v], ef) for v in range(n)], dtype=object)
    px, py, children = tidy_layout(parent, depth)
    norm = LogNorm(vmin=max(10, y[mask].min()), vmax=y[mask].max())

    # ---- choose the zoom: the substation's first branches, ending in two transformers of very
    # different size (the label behind each is set mostly by that transformer).
    def subtree(v):
        """All nodes in the subtree rooted at `v` (including `v`)."""
        out, stack = [], [v]
        while stack:
            u = stack.pop(); out.append(u); stack += children[u]
        return out

    def path_to_root(v):
        """Nodes from `v` up to the substation, inclusive."""
        out = [v]
        while parent[out[-1]] >= 0:
            out.append(parent[out[-1]])
        return out
    small = min((v for v in range(n) if kinds[v] == "transformer" and depth[v] <= 4 and mask[subtree(v)].sum() >= 2),
                key=lambda v: down[v, ef["normal_kva"]])
    big = max((v for v in range(n) if kinds[v] == "transformer" and depth[v] <= 4 and mask[subtree(v)].sum() >= 2),
              key=lambda v: down[v, ef["normal_kva"]])
    core = set(path_to_root(small)) | set(path_to_root(big)) | set(subtree(small)) | set(subtree(big))
    stubs = {c for v in core for c in children[v] if c not in core}      # branches continuing elsewhere
    zoom = sorted(core | stubs, key=lambda v: depth[v])
    zoom_set = set(zoom)

    # ---- figure
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": GRID})
    fig = plt.figure(figsize=(11, 5.8))
    ax = fig.add_axes([0.055, 0.13, 0.50, 0.78])
    bx = fig.add_axes([0.585, 0.13, 0.405, 0.78])

    # (a) whole feeder; the zoomed part gets a soft halo
    for v in range(n):
        p = parent[v]
        if p < 0:
            continue
        k = kinds[v]
        seg = ([px[p], px[p], px[v]], [py[p], py[p] + 0.5, py[v]])
        if v in core and p in core:
            ax.plot(*seg, color="#ffe08a", lw=7, solid_capstyle="round", zorder=0)
        ax.plot(*seg, color=EDGE_COLORS[k], lw={"transformer": 1.3, "switch": 1.0, "line": 0.7}[k],
                solid_capstyle="round", zorder=1)
    other = ~mask & (types != "substation")
    ax.scatter(px[other], py[other], s=4, color="#bdbdbd", zorder=2, linewidths=0)
    sc = ax.scatter(px[mask], py[mask], c=y[mask], cmap=HC_CMAP, norm=norm, s=22, zorder=3,
                    edgecolors="white", linewidths=0.6)
    r = int(np.where(types == "substation")[0][0])
    ax.scatter([px[r]], [py[r]], marker="s", s=70, color=INK, zorder=4)
    ax.annotate("substation (root)", (px[r], py[r]), xytext=(8, 2), textcoords="offset points",
                fontsize=8, color=INK, va="center")
    ax.set_ylim(depth.max() + 1.5, -2)
    ax.set_xlim(px.min() - 2, px.max() + 2)
    ax.set_xticks([])
    ax.set_ylabel("depth (hops from the substation)", color=INK2)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK2)
    ax.set_title(f"(a) Sample graph ({n} nodes, depth {depth.max()}, {int(mask.sum())} labeled meters)",
                 loc="left", fontsize=9.5, color=INK)

    # (b) zoom, re-laid out with room for labels
    zx = {}
    leaves = [v for v in sorted(zoom, key=lambda v: px[v]) if not [c for c in children[v] if c in zoom_set] or v in stubs]
    for i, v in enumerate(leaves):
        zx[v] = 1.6 * i
    for v in sorted(zoom, key=lambda v: -depth[v]):
        kids = [c for c in children[v] if c in zoom_set]
        if v not in zx:
            zx[v] = float(np.mean([zx[c] for c in kids]))
    for v in zoom:
        p = parent[v]
        if p not in zoom_set:
            continue
        k = kinds[v]
        style = dict(color=EDGE_COLORS[k], lw={"transformer": 3.4, "switch": 2.4, "line": 2.0}[k],
                     solid_capstyle="round", zorder=1)
        if v in stubs:
            bx.plot([zx[p], zx[v]], [depth[p], depth[p] + 0.55], ls=(0, (1.5, 1.5)), **{**style, "lw": 1.6})
            more = len(subtree(v))
            right = zx[v] > zx[p]
            bx.text(zx[v] + (0.12 if right else -0.12), depth[p] + 0.6, f"+{more} nodes", va="center",
                    ha="left" if right else "right", fontsize=7, color=INK2)
        else:
            bx.plot([zx[p], zx[v]], [depth[p], depth[v]], **style)
    markers = {"junction": ("o", 60), "transformer terminal": ("D", 60), "customer meter": ("o", 230),
               "substation": ("s", 130)}
    for v in zoom:
        if v in stubs:
            continue
        mk, size = markers[types[v]]
        if mask[v]:
            bx.scatter(zx[v], depth[v], c=[y[v]], cmap=HC_CMAP, norm=norm, s=size, marker=mk,
                       edgecolors="white", linewidths=1.2, zorder=3)
            bx.annotate(f"{y[v]:,.0f} kW", (zx[v], depth[v]), xytext=(0, -13), textcoords="offset points",
                        ha="center", va="top", fontsize=7.5, color=INK, fontweight="bold")
        elif types[v] == "substation":
            bx.scatter(zx[v], depth[v], color=INK, s=size, marker=mk, zorder=3)
            bx.annotate("substation", (zx[v], depth[v]), xytext=(9, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
        else:
            bx.scatter(zx[v], depth[v], color="white", edgecolors=INK2, s=size, marker=mk, linewidths=1.2, zorder=3)
    for xf in (small, big):
        t = down[xf]
        mid = ((zx[xf] + zx[parent[xf]]) / 2, (depth[xf] + depth[parent[xf]]) / 2)
        if xf == small:   # left of its low-voltage terminal
            side, anchor, offset, va = -1, (zx[xf], depth[xf]), (-14, 0), "center"
        else:             # right of its high-voltage terminal, below the stub
            side, anchor, offset, va = 1, (zx[parent[xf]] + 0.15, depth[parent[xf]] + 0.85), (0, 0), "top"
        bx.annotate(f"transformer\n{t[ef['wdg_1_kv']]:.1f} kV → {t[ef['wdg_2_kv']] * 1000:.0f} V\n"
                    f"{t[ef['normal_kva']]:,.0f} kVA", anchor, xytext=offset, textcoords="offset points",
                    ha="left" if side > 0 else "right", va=va, fontsize=7.5,
                    color="#c4521c", fontweight="bold", linespacing=1.15)
    xs = list(zx.values())
    bx.set_xlim(min(xs) - 2.6, max(xs) + 2.0)
    bx.set_ylim(max(depth[v] for v in core) + 2.6, -0.8)
    bx.axis("off")
    bx.set_title("(b) Subgraph under the substation", loc="left", fontsize=9.5, color=INK)

    # feature cards: one meter (node) and one low-voltage line (edge)
    meter = max((v for v in subtree(big) if mask[v]), key=lambda v: y[v])
    phases = "".join(c for c, k in zip("ABC", ("phase_1", "phase_2", "phase_3")) if X[meter, nf[k]] > 0)
    node_card = ("NODE  (15 features)\n"
                 f"type           customer meter\n"
                 f"demand         {X[meter, nf['load_kw']]:.0f} kW, {X[meter, nf['load_kvar']]:.0f} kvar\n"
                 f"existing solar {X[meter, nf['existing_pv_kw']]:.0f} kW\n"
                 f"voltage level  {X[meter, nf['kv_base_ln']] * 1000:.0f} V\n"
                 f"phases         {phases}\n"
                 f"LABEL  HC = {y[meter]:,.0f} kW")
    line_v = max((v for v in subtree(small) if kinds[v] == "line" and mask[v]),
                 key=lambda v: down[v, ef["length_m"]])     # a service line to a customer
    e = down[line_v]
    r_ph = max(e[ef["r_00_ohm"]], e[ef["r_11_ohm"]], e[ef["r_22_ohm"]])
    x_ph = max(e[ef["x_00_ohm"]], e[ef["x_11_ohm"]], e[ef["x_22_ohm"]])
    edge_card = ("EDGE  (59 features)\n"
                 f"type           line\n"
                 f"length         {e[ef['length_m']]:.0f} m\n"
                 f"resistance     {r_ph * 1000:.1f} mΩ\n"
                 f"reactance      {x_ph * 1000:.1f} mΩ\n"
                 f"rated current  {e[ef['normal_amps']]:,.0f} A")
    card = dict(boxstyle="round,pad=0.55,rounding_size=0.25", fc="#f6f6f6", ec=GRID, lw=0.8)
    xmin, xmax = bx.get_xlim()
    ybot = bx.get_ylim()[0]
    tn = bx.annotate(node_card, xy=(zx[meter] + 0.28, depth[meter] + 0.05), xytext=(xmax, ybot - 0.1),
                     family="DejaVu Sans Mono", fontsize=7.2, color=INK, va="bottom", ha="right", multialignment="left", bbox=card,
                     arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkA=2, shrinkB=0,
                                     connectionstyle="arc3,rad=0.25"), zorder=6)
    em = ((zx[line_v] + zx[parent[line_v]]) / 2, (depth[line_v] + depth[parent[line_v]]) / 2)
    bx.annotate(edge_card, xy=em, xytext=(xmin, ybot - 0.1), family="DejaVu Sans Mono", fontsize=7.2, color=INK,
                va="bottom", ha="left", multialignment="left", bbox=card,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkA=2, shrinkB=2,
                                connectionstyle="arc3,rad=0.25"), zorder=6)

    # legends and colorbar
    handles = [Line2D([], [], color=EDGE_COLORS["line"], lw=1.8, label="line"),
               Line2D([], [], color=EDGE_COLORS["transformer"], lw=2.4, label="transformer"),
               Line2D([], [], color=EDGE_COLORS["switch"], lw=1.8, label="switch"),
               Line2D([], [], marker="o", ls="", mfc="#2370cd", mec="white", ms=7, label="customer meter (labeled)"),
               Line2D([], [], marker="D", ls="", mfc="white", mec=INK2, ms=5, label="transformer terminal"),
               Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=5, label="junction"),
               Line2D([], [], marker="s", ls="", mfc=INK, mec=INK, ms=6, label="substation"),
               Line2D([], [], color="#ffe08a", lw=6, label="shown in (b)")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.045, 0.005), ncol=8, frameon=False,
               fontsize=7.5, labelcolor=INK, handlelength=1.5, columnspacing=1.0, handletextpad=0.5)
    cax = fig.add_axes([0.835, 0.075, 0.15, 0.018])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_label("hosting-capacity label (kW, log scale)", fontsize=7.5, color=INK2, labelpad=2)
    ticks = [t for t in (30, 100, 300, 1000, 3000) if norm.vmin <= t <= norm.vmax]
    cb.set_ticks(ticks, labels=[f"{t:,}" for t in ticks])
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=7, colors=INK2)
    cb.outline.set_visible(False)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig0_sample_graph.{ext}", dpi=220, facecolor="white")
    print(f"{args.feeder} {args.snapshot}: {n} nodes; zoom {len(zoom)} nodes, transformers {small} and {big}; "
          f"meter {meter}, edge into {line_v}")


if __name__ == "__main__":
    main()
