"""Paired feeder-bootstrap of SweepGNN against the other models in the plot-data predictions file.

    .venv/bin/python scripts/bootstrap_sweepgnn_vs_gnn.py docs/figures/data/test_predictions.csv.gz
Negative = SweepGNN better. Each model's error is averaged over its 3 seeds; same feeder resample for every model.
"""
import csv, gzip, re, sys
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "docs/figures/data/test_predictions.csv.gz"
rows = list(csv.DictReader(gzip.open(path, "rt")))
y = np.array([float(r["y_true_kw"]) for r in rows])
_, inv = np.unique([r["feeder_id"] for r in rows], return_inverse=True)
F = inv.max() + 1
C = np.bincount(inv, minlength=F).astype(float)
w = np.random.default_rng(0).multinomial(F, np.full(F, 1 / F), size=4000).astype(float)


def err(m):
    """Seed-averaged per-bus (abs kW error, abs log1p error) for model key `m`; predictions clipped at 0."""
    cs = [c for c in rows[0] if re.fullmatch(rf"pred_{m}_s\d", c)]
    P = [np.clip(np.array([float(r[c]) for r in rows]), 0, None) for c in cs]
    return (np.mean([np.abs(p - y) for p in P], axis=0),
            np.mean([np.abs(np.log1p(p) - np.log1p(y)) for p in P], axis=0))


# Pooled MAE for each of the 4000 feeder resamples (rows of w are feeder multiplicities).
boot = lambda e: (w @ np.bincount(inv, weights=e, minlength=F)) / (w @ C)
ref = err("sweepgnn")
print("sweepgnn minus model (negative = sweepgnn better); 95% feeder-bootstrap CI")
for m in ("gine_l16", "gatv2_l16", "sage_l8", "gcn_l8", "sweepgnn_down"):
    e = err(m)
    for i, name in enumerate(("mae_kw", "mae_log")):
        d = boot(ref[i]) - boot(e[i])
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"  vs {m:14s} {name:8s} {ref[i].mean() - e[i].mean():+.4g} [{lo:+.4g}, {hi:+.4g}]")
