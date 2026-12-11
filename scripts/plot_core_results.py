"""Render the five three-seed release-test figures from committed scoring records.

    python3 scripts/plot_core_results.py [--chart all|mae|log-mae|f1|false-approvals|false-rejections]
                                         [--request-kw 50] [--out docs/figures/core]

Each bar is one model (mean over seeds 0-2, error bar = std over seeds), colored by family.
Records are the results/*.json score files written by `solar_hc.learning.evaluate score`,
selected with report_tables.pick. The approval charts treat a request of `--request-kw` kW as
approved when the predicted HC is at least that size.
"""

import argparse
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from report_tables import HEADLINE, REPO, pick


MODELS = [
    ("mlp", "MLP", "#F5D9D6"),
    ("lgbm-node", "LightGBM\nnode", "#EFC6C1"),
    ("lgbm-tree", "LightGBM\ntree", "#E4A7A2"),
    ("gcn-l8-admit-log", "GCN", "#E1F1E2"),
    ("sage-l8-logl1", "GraphSAGE", "#C7E6C8"),
    ("gatv2-l16-logl1", "GATv2", "#B1DBB4"),
    ("gine-l8-logl1", "GINE", "#90CA96"),
    ("sweepgnn", "SweepGNN\nboth sweeps", "#AAC5E1"),
    ("sweepgnn-down-only-e300", "SweepGNN\ndown only", "#6799C9"),
]
FAMILIES = [
    ("Feature-based baselines", "#EFC6C1"),
    ("Message-passing GNNs", "#B1DBB4"),
    ("SweepGNN", "#80A9D3"),
]
# Title, axis label, numeric format, suffix
CHARTS = {
    "mae": ("Test Mean Absolute Error by Model (↓)", "Test MAE (kW)", ".2f", ""),
    "log-mae": ("Test Mean Absolute Log Error by Model (↓)", "Mean absolute log error", ".3f", ""),
    "f1": ("Test F1 Score by Model for {kw} kW Requests (↑)", "Test F1 score", ".4f", ""),
    "false-approvals": ("False Approvals for {kw} kW Requests (↓)", "Infeasible approvals (% of approved requests)", ".2f", "%"),
    "false-rejections": ("False Rejections for {kw} kW Requests (↓)", "Rejected requests (% of feasible requests)", ".2f", "%"),
}


def seed_score(record, chart, kw):
    """Value of `chart` for one seed's score record (MAE in kW, log MAE, F1, or a rate in %).

    F1 is rebuilt from the stored rates: precision = 1 - false-approval rate (share of approved
    requests that are infeasible) and recall = 1 - missed-approval rate (share of feasible
    requests rejected).
    """
    metrics = record["metrics"]
    if chart in ("mae", "log-mae"):
        key = "mae_kw" if chart == "mae" else "mae_log"
        return metrics[key]["value"]

    false = metrics[f"false_approval_{kw}kw"]["value"]
    missed = metrics[f"missed_approval_{kw}kw"]["value"]
    if chart == "false-approvals":
        return 100 * false
    if chart == "false-rejections":
        return 100 * missed
    precision, recall = 1 - false, 1 - missed
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def plot(chart, kw, records, out):
    """Draw one sorted bar chart and save it as <out>/<stem>.{png,pdf}."""
    title, ylabel, fmt, suffix = CHARTS[chart]
    rows = []
    for model, label, color in MODELS:
        values = [seed_score(record, chart, kw) for record in records[model]]
        if not all(isfinite(value) for value in values):
            raise ValueError(f"{model}: undefined {chart} at {kw} kW")
        rows.append((mean(values), stdev(values), label, color))
    rows.sort(key=lambda row: row[0], reverse=chart == "f1")

    peak = max(avg + sd for avg, sd, _, _ in rows)
    limit = max(1.16 * peak, 0.001)
    padding = limit * .018
    fig, ax = plt.subplots(figsize=(11.3, 4.45))
    fig.subplots_adjust(left=.08, right=.99, bottom=.17, top=.79)
    fig.suptitle(title.format(kw=kw), y=.97, fontsize=18, fontweight="semibold")
    if chart == "mae":
        limit, padding = max(29, peak + 2), .55
        ax.set_yticks(range(0, int(limit) + 1, 5))
    elif chart == "f1":
        limit, padding = 1.09, .015
        ax.set_yticks([0, .2, .4, .6, .8, 1])
    elif chart == "log-mae":
        padding = peak * .018

    for x, (avg, sd, label, color) in enumerate(rows):
        ax.bar(x, avg, width=.76, color=color, edgecolor="#232323", linewidth=1.05,
               yerr=sd, error_kw=dict(elinewidth=1.1, capsize=3, capthick=1.1, ecolor="#222222"))
        ax.text(x, avg + sd + padding, f"{avg:{fmt}}{suffix}", ha="center", va="bottom", size=10)
    ax.set_xticks(range(len(rows)), [row[2] for row in rows], fontsize=10)
    ax.set(xlim=(-.55, len(rows) - .45), ylim=(0, limit), ylabel=ylabel)
    ax.tick_params(axis="x", length=0, pad=7)
    handles = [Patch(facecolor=color, edgecolor="#232323", linewidth=.8, label=name)
               for name, color in FAMILIES]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, .885),
               ncol=3, frameon=False, fontsize=10)
    stem = chart if chart in ("mae", "log-mae") else f"{chart}-{kw}kw"
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def main():
    """Load and check the release-test records for every model, then draw the requested charts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart", choices=["all", *CHARTS], default="all")
    parser.add_argument("--request-kw", type=int, choices=[5, 10, 20, 50, 100], default=50)
    parser.add_argument("--out", type=Path, default=REPO / "docs/figures/core")
    args = parser.parse_args()
    prefixes = {model: prefix for _, model, prefix, _, _ in HEADLINE}
    records = {}
    for model, _, _ in MODELS:
        runs = pick(model, prefixes.get(model, ""))
        if sorted(r["seed"] for r in runs) != [0, 1, 2]:
            raise ValueError(f"{model}: expected one release-test record for each seed 0, 1, 2")
        if any(r["dataset_id"] != "c27159dbfbae" or r["feeders"] != 59 for r in runs):
            raise ValueError(f"{model}: expected the 59-feeder release test set")
        records[model] = runs

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.linewidth": 1.25,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    args.out.mkdir(parents=True, exist_ok=True)
    for chart in CHARTS if args.chart == "all" else [args.chart]:
        plot(chart, args.request_kw, records, args.out)


if __name__ == "__main__":
    main()
