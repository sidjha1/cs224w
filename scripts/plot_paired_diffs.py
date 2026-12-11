"""Forest plot of paired feeder-bootstrap differences (reads docs/figures/data/bootstrap_ci.csv).

    .venv/bin/python scripts/plot_paired_diffs.py   # run scripts/bootstrap_ci.py first
Writes docs/figures/fig6_paired_differences.png.
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from make_plots import OUT, REPO

NAMES = {"lgbm_tree": "full", "lgbm_node": "node only", "mlp": "MLP", "lgbm_abl_local": "node+local",
         "lgbm_abl_path": "node+path", "lgbm_abl_local_down": "node+local+down",
         "lgbm_abl_local_path": "node+local+path"}


def main():
    """Plot each paired difference with its 95% CI, one panel per metric."""
    with open(REPO / "docs" / "figures" / "data" / "bootstrap_ci.csv") as handle:
        rows = [r for r in csv.DictReader(handle) if r["kind"] == "diff"]
    labels = [f"{NAMES[r['a']]}  vs  {NAMES[r['b']]}" for r in rows if r["metric"] == "mae_kw"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, (metric, xlabel) in zip(axes, [("mae_kw", "MAE difference A - B (kW)"), ("mae_log", "mae_log difference A - B")]):
        rs = [r for r in rows if r["metric"] == metric]
        ys = list(range(len(rs)))[::-1]
        for y, r in zip(ys, rs):
            est, lo, hi = float(r["estimate"]), float(r["ci_lo"]), float(r["ci_hi"])
            ax.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt="o", color="k", capsize=3)
        ax.axvline(0, color="r", ls="--", lw=1)
        ax.set_yticks(ys)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel(xlabel)
    fig.suptitle("Paired differences on the same 59 test feeders (95% feeder-bootstrap CI; left of 0 = first model better)")
    fig.tight_layout()
    fig.savefig(OUT / "fig6_paired_differences.png", dpi=150)
    print("wrote", OUT / "fig6_paired_differences.png")


if __name__ == "__main__":
    main()
