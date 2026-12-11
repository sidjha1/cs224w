"""Feeder-level bootstrap CIs (test split) for the non-graph models and ablation variants.

    .venv/bin/python scripts/bootstrap_ci.py
Resamples the 59 test feeders with replacement (same resample for every model, so differences are paired),
recomputes pooled MAE per seed, averages over seeds. Writes docs/figures/data/bootstrap_ci.csv.
Does not capture training-set variability (one fixed train/val/test split).
"""
import csv

import numpy as np

from make_plots import DEFAULT_DATASET, REPO, get_errors, load_index

KEYS = ["lgbm_tree", "lgbm_node", "mlp", "lgbm_abl_local", "lgbm_abl_path", "lgbm_abl_local_down", "lgbm_abl_local_path"]
PAIRS = [("lgbm_tree", "lgbm_node"), ("lgbm_tree", "mlp"), ("lgbm_abl_local", "lgbm_node"),
         ("lgbm_abl_path", "lgbm_node"), ("lgbm_abl_path", "lgbm_abl_local"),
         ("lgbm_abl_local_down", "lgbm_abl_local"), ("lgbm_abl_local_path", "lgbm_tree"),
         ("lgbm_abl_local_path", "lgbm_abl_path")]
METRICS = {"mae_kw": 3, "mae_log": 4}
B = 4000


def main():
    """Compute per-model and paired-difference bootstrap CIs, print them and write the CSV."""
    index = load_index(DEFAULT_DATASET)
    store = {k: get_errors(index, k) for k in KEYS}
    mask = store["lgbm_tree"][0]
    # inv maps each test bus to a feeder index 0..F-1. A bootstrap resample is a vector of feeder
    # multiplicities (row of w); pooled MAE of a resample = sum_f w_f * err_sum_f / sum_f w_f * n_f.
    _, inv = np.unique(index.feeder[mask], return_inverse=True)
    F = inv.max() + 1
    counts = np.bincount(inv, minlength=F).astype(float)
    w = np.random.default_rng(0).multinomial(F, np.full(F, 1 / F), size=B).astype(float)
    denom = w @ counts
    print(f"{mask.sum()} test buses, {F} feeders, {B} bootstrap resamples")

    def boot(key, which, seeds=None):
        """Bootstrap distribution (length B) of seed-averaged pooled error for model `key`.

        `which` indexes the get_errors tuple (3 = abs error in kW, 4 = abs log error).
        """
        err = store[key][which] if seeds is None else store[key][which][seeds]
        S = np.stack([np.bincount(inv, weights=e, minlength=F) for e in err])
        return ((w @ S.T) / denom[:, None]).mean(1)

    def point(key, which):
        """Point estimate: pooled error per seed, averaged over seeds."""
        return store[key][which].mean(1).mean()

    rows = []
    print("\nper model (mean over 3 seeds, 95% feeder-bootstrap CI)")
    for k in KEYS:
        line = f"  {k:22s}"
        for m, which in METRICS.items():
            lo, hi = np.percentile(boot(k, which), [2.5, 97.5])
            rows.append(["model", k, "", m, point(k, which), lo, hi, ""])
            line += f" {m} {point(k, which):.4g} [{lo:.4g}, {hi:.4g}]"
        print(line)

    print("\npaired differences A - B (negative = A better)")
    for a, b in PAIRS:
        line = f"  {a} - {b}"
        for m, which in METRICS.items():
            d = boot(a, which) - boot(b, which)
            lo, hi = np.percentile(d, [2.5, 97.5])
            p = (d < 0).mean()
            rows.append(["diff", a, b, m, point(a, which) - point(b, which), lo, hi, p])
            line += f"\n      {m}: {point(a, which) - point(b, which):+.4g} [{lo:+.4g}, {hi:+.4g}] P(A better)={p:.3f}"
        print(line)

    d = boot("lgbm_tree", 3, [0]) - boot("lgbm_abl_local", 3, [0])
    print(f"\nsanity, seed 0 tree - local mae_kw: {d.mean():+.2f} [{np.percentile(d, 2.5):+.2f}, "
          f"{np.percentile(d, 97.5):+.2f}]   (evaluate compare gave -14.9 [-21.01, -9.945])")

    out = REPO / "docs" / "figures" / "data" / "bootstrap_ci.csv"
    with open(out, "w", newline="") as handle:
        w_ = csv.writer(handle)
        w_.writerow(["kind", "a", "b", "metric", "estimate", "ci_lo", "ci_hi", "p_a_better"])
        w_.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
