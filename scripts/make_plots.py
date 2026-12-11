"""Figures for the non-graph baselines, built from the saved predictions (test split).

    .venv/bin/python scripts/make_plots.py               # figures 1-5 (needs runs/release predictions)
    .venv/bin/python scripts/make_plots.py --speed-only  # figure 5 only, from docs/figures/data/
Writes PNGs to docs/figures/. Also a small library: MODELS, SEEDS, pred_path and get_errors are
imported by export_plot_data.py and bootstrap_ci.py. Error bars are the standard deviation over 3 seeds only
(they do not include feeder-level uncertainty; use `evaluate score` CIs for that).
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solar_hc.learning.evaluate import DEFAULT_DATASET, REPO, align, load_index, read_predictions

MODELS = [("lgbm_tree", "LightGBM + tree features", "#1b9e77"),
          ("lgbm_node", "LightGBM, node only", "#d95f02"),
          ("mlp", "MLP, node only", "#7570b3")]
SEEDS = (0, 1, 2)
ORDER = {
    "depth_bin": ["0-5", "6-10", "11-20", "21-40", "41+"],
    "feeder_size_bin": ["0-19", "20-99", "100-499", "500+"],
    "environment": ["rural", "urban", "industrial"],
    "region": ["AUS", "GSO", "SFO"],
    "label_bin_kw": ["0-50", "50-200", "200-1000", "1000+"],
}
OUT = REPO / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def pred_path(key, seed, holdout=None):
    """Path of runs/release/<key>[_holdout_<region>]_s<seed>/predictions.csv.gz."""
    tag = f"{key}_holdout_{holdout}" if holdout else key
    return REPO / "runs" / "release" / f"{tag}_s{seed}" / "predictions.csv.gz"


def get_errors(index, key, holdout=None, split="test"):
    """(seeds, n) absolute errors in kW and in log1p space, plus predictions, for one model.

    Returns:
        (mask, y, P, abs_err_kw, abs_err_log): `mask` selects the labeled `split` buses of `index`,
        `y` their labels (kW), and the last three are [seeds, buses] arrays. Callers index this
        tuple by position (3 = kW error, 4 = log error).
    """
    preds = []
    for seed in SEEDS:
        p, mask = align(index, read_predictions(pred_path(key, seed, holdout)), split)
        preds.append(p)
    y = index.y[mask]
    P = np.stack(preds)
    return mask, y, P, np.abs(P - y), np.abs(np.log1p(P) - np.log1p(y))


def grouped_bars(ax, labels, series, ylabel=None, log=False):
    """Draw side-by-side bars on `ax`; `series` is a list of (name, color, means, stds) per model."""
    x = np.arange(len(labels))
    w = 0.8 / len(series)
    for k, (name, color, mean, std) in enumerate(series):
        ax.bar(x + (k - (len(series) - 1) / 2) * w, mean, w, yerr=std, color=color, label=name, capsize=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    if ylabel:
        ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")


def group_values(index, mask, group):
    """Group label of every masked bus, and the group names present, in the display ORDER."""
    present = set(index.group_values(group)[mask])
    names = [g for g in ORDER[group] if g in present]
    return index.group_values(group)[mask], names


def main():
    """Print a sanity-check MAE per model, then draw figures 1-5."""
    index = load_index(DEFAULT_DATASET)
    data = {key: get_errors(index, key) for key, _, _ in MODELS}
    mask, y = data["lgbm_tree"][0], data["lgbm_tree"][1]
    print(f"test: {mask.sum()} labeled buses")
    for key, name, _ in MODELS:   # sanity check against the results table
        e = data[key][3].mean(1)
        print(f"  {name}: pooled test MAE {e.mean():.2f} +- {e.std(ddof=1):.2f} kW over seeds")

    # ---- Figure 1: error breakdowns
    groups = ["depth_bin", "feeder_size_bin", "environment", "region"]
    titles = ["tree depth of the bus", "feeder size (buses)", "environment", "region"]
    fig, axes = plt.subplots(2, 4, figsize=(17, 7))
    for col, (group, title) in enumerate(zip(groups, titles)):
        vals, names = group_values(index, mask, group)
        counts = [int((vals == g).sum()) for g in names]
        labels = [f"{g}\n(n={c:,})" for g, c in zip(names, counts)]
        for row, (which, ylabel) in enumerate([(3, "MAE (kW)"), (4, "mae_log = mean |log1p(pred) - log1p(true)|")]):
            series = []
            for key, name, color in MODELS:
                err = data[key][which]
                per = np.stack([[err[s][vals == g].mean() for g in names] for s in range(len(SEEDS))])
                series.append((name, color, per.mean(0), per.std(0, ddof=1)))
            grouped_bars(axes[row, col], labels, series, ylabel if col == 0 else None)
            axes[row, col].set_title(f"by {title}", fontsize=10)
    # shared legend at the bottom so it never covers any bars
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=9)
    fig.suptitle("Test error breakdowns (3 seeds, error bars = std over seeds)")
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(OUT / "fig1_breakdowns.png", dpi=150)
    plt.close(fig)

    # ---- Figure 2: where the kW error comes from (label range)
    vals, names = group_values(index, mask, "label_bin_kw")
    counts = np.array([(vals == g).sum() for g in names])
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    labels = [f"{g} kW" for g in names]
    mae_series, share_series = [], []
    for key, name, color in MODELS:
        err = data[key][3]
        per = np.stack([[err[s][vals == g].mean() for g in names] for s in range(len(SEEDS))])
        share = np.stack([[err[s][vals == g].sum() / err[s].sum() for g in names] for s in range(len(SEEDS))])
        mae_series.append((name, color, per.mean(0), per.std(0, ddof=1)))
        share_series.append((name, color, share.mean(0), share.std(0, ddof=1)))
        print(f"  {name}: share of total kW error by label bin " +
              ", ".join(f"{g}={v:.0%}" for g, v in zip(names, share.mean(0))))
    axes[0].bar(labels, counts / counts.sum(), color="gray")
    axes[0].set_title("share of buses")
    axes[0].set_yscale("log")
    grouped_bars(axes[1], labels, mae_series, "MAE (kW)", log=True)
    axes[1].set_title("MAE by true label range")
    grouped_bars(axes[2], labels, share_series, "fraction of total absolute error")
    axes[2].set_title("share of total kW error")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_label_range.png", dpi=150)
    plt.close(fig)

    # ---- Figure 3: predicted vs true (seed 0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    for ax, key, name in zip(axes, ["lgbm_tree", "lgbm_node"], ["LightGBM + tree features", "LightGBM, node only"]):
        pred = data[key][2][0]
        hb = ax.hexbin(np.log10(1 + y), np.log10(1 + pred), gridsize=70, bins="log", cmap="viridis", mincnt=1)
        top = max(np.log10(1 + y).max(), np.log10(1 + pred).max())
        ax.plot([0, top], [0, top], "r--", lw=1)
        ax.set_title(f"{name} (test, seed 0)")
        ax.set_xlabel("true HC: log10(1 + kW)")
    axes[0].set_ylabel("predicted HC: log10(1 + kW)")
    fig.colorbar(hb, ax=axes, label="buses (log scale)")
    fig.savefig(OUT / "fig3_pred_vs_true.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 4: region holdout, paired on the region's release-test feeders
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for col, region in enumerate(["AUS", "GSO", "SFO"]):
        idx = load_index(DEFAULT_DATASET, REPO / "configs" / "splits" / f"holdout_{region}_paired.json")
        n_feeders = len(set(idx.feeder[idx.select("test")]))
        for row, (which, ylabel) in enumerate([(3, "MAE (kW)"), (4, "mae_log")]):
            normal, held = [], []
            for key, name, color in MODELS:
                for store, hold in ((normal, None), (held, region)):
                    err = get_errors(idx, key, hold)[which]
                    per = err.mean(1)
                    store.append((per.mean(), per.std(ddof=1)))
            x = np.arange(len(MODELS))
            ax = axes[row, col]
            ax.bar(x - 0.2, [m for m, _ in normal], 0.4, yerr=[s for _, s in normal],
                   color=[c for _, _, c in MODELS], capsize=2, label="trained on all regions")
            ax.bar(x + 0.2, [m for m, _ in held], 0.4, yerr=[s for _, s in held],
                   color=[c for _, _, c in MODELS], hatch="//", alpha=0.6, capsize=2, label="region held out")
            ax.set_xticks(x)
            ax.set_xticklabels(["tree", "node", "MLP"])
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 0:
                ax.set_title(f"{region} test feeders ({n_feeders} feeders)")
            if row == 0 and col == 0:
                ax.legend(fontsize=8)
    fig.suptitle("Region holdout: same feeders, solid = normal model, hatched = region never seen (3 seeds)")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_region_holdout.png", dpi=150)
    plt.close(fig)

    speed_figure()
    print("wrote figures to", OUT)


def speed_figure():
    """Figure 5. Reads only the committed timing summaries in docs/figures/data/, so it runs without predictions.

    All rows use the same 200 test graphs. Solid bars: one graph at a time, 1 thread, file loading
    included. Light bars: batches of 32 graphs, 4 threads, graphs already in memory (GNNs only).
    """
    data = OUT / "data"
    lgbm = json.loads((data / "timing_summary.json").read_text())
    gnn = json.loads((data / "timing_gnns.json").read_text())["models"]
    rows = [("OpenDSS label search", lgbm["opendss_s_per_graph"], None, "#999999"),
            ("LightGBM + tree features", lgbm["by_threads"]["1"]["total_with_loading_s"], None, "#1b9e77")]
    names = {"gcn-l8": "GCN (8 layers)", "sage-l8": "GraphSAGE (8 layers)", "gatv2-l16": "GATv2 (16 layers)",
             "gine-l16": "GINE (16 layers)", "sweepgnn": "SweepGNN", "sweepgnn-down-only": "SweepGNN, down-only"}
    for key, label in names.items():
        m = gnn[key]
        rows.append((label, m["by_threads"]["1"]["total_with_loading_s"], m["batched32_4threads_predict_s_per_graph"],
                     "#e7298a" if key.startswith("sweepgnn") else "#257de0"))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    y = np.arange(len(rows))[::-1]
    h = 0.38
    for yi, (label, single, batched, color) in zip(y, rows):
        off = h / 2 if batched is not None else 0
        ax.barh(yi + off, single, h, color=color)
        ax.text(single * 1.12, yi + off, f"{single * 1000:,.1f} ms" if single < 1 else f"{single:.1f} s",
                va="center", fontsize=8)
        if batched is not None:
            ax.barh(yi - off, batched, h, color=color, alpha=0.4)
            ax.text(batched * 1.12, yi - off, f"{batched * 1000:,.1f} ms", va="center", fontsize=8, color="#666666")
    ax.set_yticks(y, [r[0] for r in rows], fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(3e-4, 80)
    ax.set_xlabel("seconds per graph (log scale)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#666666", label="one graph, 1 thread, with file loading"),
                       Patch(color="#666666", alpha=0.4, label="batch of 32 graphs, 4 threads, in memory")],
              loc="lower right", fontsize=8, frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"Inference time on a laptop CPU, {lgbm['graphs']} test graphs (~{lgbm['mean_labeled_buses_per_graph']:.0f} "
                 "labeled nodes each)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_speed.png", dpi=150)
    plt.close(fig)

if __name__ == "__main__":
    import sys
    speed_figure() if "--speed-only" in sys.argv else main()
