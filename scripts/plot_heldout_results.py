"""Render one sorted MAE chart per held-out region from the committed test scores.

    python3 scripts/plot_heldout_results.py [--metric mae_kw|mae_log] [--out docs/figures/heldout]

For each region R, the models trained on holdout_<R> (R never seen in train/val) are scored on
all of R's feeders. Each chart shows the mean and sample SD over three seeds.
"""

import argparse
from math import ceil
from pathlib import Path
from statistics import mean, stdev

from plot_core_results import FAMILIES, MODELS, Patch, plt
from report_tables import MODELS as REPORT_MODELS
from report_tables import REPO, pick


def region_scores(region, feeders, metric="mae_kw"):
    """(mean MAE, std MAE, label, color) per model for one held-out region, sorted by mean.

    `feeders` is the expected number of test feeders, used as a consistency check.
    """
    split = f"holdout_{region}"
    directories = {model: directory for _, model, _, directory, _ in REPORT_MODELS}
    rows = []
    for model, label, color in MODELS:
        prefix = f"{directories[model]}/{split}_s" if model in directories else ""
        records = pick(model, prefix, splits=split, trained_on=split)
        if sorted(r["seed"] for r in records) != [0, 1, 2]:
            raise ValueError(f"{region}/{model}: expected seeds 0, 1, 2")
        if any(r["feeders"] != feeders or r["dataset_id"] != "c27159dbfbae" for r in records):
            raise ValueError(f"{region}/{model}: unexpected feeder count or dataset")
        values = [r["metrics"][metric]["value"] for r in records]
        rows.append((mean(values), stdev(values), label, color))
    return sorted(rows)


def main():
    """Draw one chart per region with a shared y-axis limit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO / "docs/figures/heldout")
    parser.add_argument("--metric", choices=("mae_kw", "mae_log"), default="mae_kw")
    args = parser.parse_args()
    out = args.out
    regions = {"AUS": 127, "GSO": 61, "SFO": 204}  # feeders per region in the corpus
    scores = {region: region_scores(region, count, args.metric) for region, count in regions.items()}
    peak = max(avg + sd for rows in scores.values() for avg, sd, _, _ in rows)
    if args.metric == "mae_log":
        title, ylabel, stem = "Mean Absolute Log Error", "Mean absolute log error", "log-error"
        limit, padding, digits = ceil(peak * 1.16 * 20) / 20, peak * .018, 3
    else:
        title, ylabel, stem = "Mean Absolute Error", "Test MAE (kW)", "sorted"
        limit, padding, digits = 5 * ceil((peak + 3) / 5), .7, 2
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.linewidth": 1.25,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    for region, rows in scores.items():
        fig, ax = plt.subplots(figsize=(11.3, 4.45))
        fig.subplots_adjust(left=.08, right=.99, bottom=.17, top=.79)
        fig.suptitle(f"Held-Out {region}: Test {title} by Model (↓)",
                     y=.97, fontsize=18, fontweight="semibold")
        for x, (avg, sd, label, color) in enumerate(rows):
            ax.bar(x, avg, width=.76, color=color, edgecolor="#232323", linewidth=1.05,
                   yerr=sd, error_kw=dict(elinewidth=1.1, capsize=3, capthick=1.1, ecolor="#222222"))
            ax.text(x, avg + sd + padding, f"{avg:.{digits}f}", ha="center", va="bottom", size=10)
        ax.set_xticks(range(len(rows)), [r[2] for r in rows], fontsize=10)
        ax.set(xlim=(-.55, len(rows) - .45), ylim=(0, limit), ylabel=ylabel)
        ax.tick_params(axis="x", length=0, pad=7)
        handles = [Patch(facecolor=color, edgecolor="#232323", linewidth=.8, label=name)
                   for name, color in FAMILIES]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, .885),
                   ncol=3, frameon=False, fontsize=10)
        for ext in ("png", "pdf"):
            fig.savefig(out / f"heldout-{region}-{stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=.12)
        plt.close(fig)


if __name__ == "__main__":
    main()
