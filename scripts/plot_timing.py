"""Inference-time figures in the style of plot_core_results.py (same colors, families and layout).

    python3 scripts/plot_timing.py [--out docs/figures/core]
Reads the committed timing summaries (docs/figures/data/timing_summary.json for LightGBM and the
OpenDSS reference, timing_gnns.json for every GNN; see scripts/time_gnns.py) and writes
  timing-per-graph.{png,pdf}  one graph at a time, 1 thread, file loading included, with OpenDSS
  timing-batched.{png,pdf}    GNNs on batches of 32 graphs, 4 threads, graphs already in memory
The MLP and node-only LightGBM were not timed, so they are not shown.
"""
import argparse
import json
from pathlib import Path

from matplotlib.ticker import FuncFormatter

from plot_core_results import FAMILIES, MODELS, Patch, plt
from report_tables import REPO

DATA = REPO / "docs" / "figures" / "data"
TIMING_KEYS = {"lgbm-tree": None, "gcn-l8-admit-log": "gcn-l8", "sage-l8": "sage-l8", "gatv2-l16": "gatv2-l16",
               "gine-l16": "gine-l16", "sweepgnn": "sweepgnn", "sweepgnn-down-only-e300": "sweepgnn-down-only"}
SIMULATOR = ("OpenDSS\nsimulation", "#D9D9D9")


def fmt_time(seconds):
    """Human-readable duration: seconds above 1 s, milliseconds below."""
    return f"{seconds:.1f} s" if seconds >= 1 else f"{seconds * 1000:.1f} ms"


def speedup(x):
    """Two significant figures: the timings are means of two runs and OpenDSS was timed on another machine."""
    digits = len(str(int(x))) - 2
    return f"~{round(x, -digits):,.0f}×"


def family_of(model):
    """Family name of a model, as in plot_core_results.FAMILIES."""
    if model.startswith("sweepgnn"):
        return "SweepGNN"
    if model.startswith(("gcn", "sage", "gatv2", "gine")):
        return "Message-passing GNNs"
    return "Feature-based baselines"


def draw(rows, title, ylabel, out, stem, opendss_s, show_simulator):
    """Log-scale bars, sorted fastest first, each labeled with its time and speedup over OpenDSS."""
    fig, ax = plt.subplots(figsize=(11.3, 4.45))
    fig.subplots_adjust(left=.08, right=.99, bottom=.17, top=.79)
    fig.suptitle(title, y=.97, fontsize=18, fontweight="semibold")
    for x, (value, label, color) in enumerate(rows):
        ax.bar(x, value, width=.76, color=color, edgecolor="#232323", linewidth=1.05)
        speed = "" if label == SIMULATOR[0] else f"\n{speedup(opendss_s / value)} faster"
        ax.text(x, value * 1.18, fmt_time(value) + speed, ha="center", va="bottom", size=10, linespacing=1.15)
    ax.set_yscale("log")
    top = max(v for v, _, _ in rows)
    ax.set_ylim(min(v for v, _, _ in rows) / 3, top * (5 if show_simulator else 4))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_time(v).replace(".0 ", " ")))
    ax.set_xticks(range(len(rows)), [r[1] for r in rows], fontsize=10)
    ax.set(xlim=(-.55, len(rows) - .45), ylabel=ylabel)
    ax.tick_params(axis="x", length=0, pad=7)
    shown = {color for _, _, color in rows}
    present = {family_of(m) for m, _, c in MODELS if c in shown}
    families = [f for f in FAMILIES if f[0] in present] + ([("Physics simulator", SIMULATOR[1])] if show_simulator else [])
    handles = [Patch(facecolor=color, edgecolor="#232323", linewidth=.8, label=name) for name, color in families]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, .885), ncol=len(families),
               frameon=False, fontsize=10)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def main():
    """Collect per-graph and batched timings for every timed model and draw both figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO / "docs/figures/core")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    lgbm = json.loads((DATA / "timing_summary.json").read_text())
    gnn = json.loads((DATA / "timing_gnns.json").read_text())["models"]
    opendss_s = lgbm["opendss_s_per_graph"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.linewidth": 1.25,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    single, batched = [], []
    for model, label, color in MODELS:
        if model not in TIMING_KEYS:
            continue
        key = TIMING_KEYS[model]
        if key is None:
            single.append((lgbm["by_threads"]["1"]["total_with_loading_s"], label, color))
            continue
        single.append((gnn[key]["by_threads"]["1"]["total_with_loading_s"], label, color))
        batched.append((gnn[key]["batched32_4threads_predict_s_per_graph"], label, color))
    single.sort()
    batched.sort()
    single.append((opendss_s, *SIMULATOR))

    n = lgbm["graphs"]
    draw(single, "Inference Time per Feeder Graph (↓)", "Seconds per graph (log scale)", out,
         "timing-per-graph", opendss_s, show_simulator=True)
    draw(batched, "GNN Inference Time per Graph, Batched (↓)", "Seconds per graph (log scale)", out,
         "timing-batched", opendss_s, show_simulator=False)
    print(f"wrote {out}/timing-per-graph.(png|pdf) and timing-batched.(png|pdf) from {n} test graphs")


if __name__ == "__main__":
    main()
