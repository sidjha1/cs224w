"""Paired feeder-bootstrap of lgbm_tree vs the GNN columns in a plot-data predictions file.

    .venv/bin/python scripts/bootstrap_vs_gnn.py /tmp/sid_test_predictions.csv.gz
Same resample of the test feeders for every model; each model's error is averaged over its seeds.
mae_log is assumed to be mean |log1p(pred) - log1p(true)|; the lgbm_tree line is a check against the known tables.
"""
import csv
import gzip
import re
import sys

import numpy as np

B = 4000
path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/sid_test_predictions.csv.gz"
with gzip.open(path, "rt") as handle:
    rows = list(csv.DictReader(handle))
cols = rows[0].keys()
y = np.array([float(r["y_true_kw"]) for r in rows])
_, inv = np.unique([r["feeder_id"] for r in rows], return_inverse=True)
F = inv.max() + 1
models = {}
for c in cols:
    m = re.fullmatch(r"pred_(.+)_s(\d+)", c)
    if m:
        models.setdefault(m.group(1), []).append(c)
print(f"{len(y)} test buses, {F} feeders, models: {', '.join(models)}")


def per_seed_errors(model):
    """Per-seed, per-bus errors for `model`: (abs kW error, abs log1p error), each shaped [seeds, buses]."""
    kw, lg = [], []
    for c in models[model]:
        p = np.clip(np.array([float(r[c]) for r in rows]), 0, None)
        assert np.isfinite(p).all(), f"non-finite values in {c}"
        kw.append(np.abs(p - y))
        lg.append(np.abs(np.log1p(p) - np.log1p(y)))
    return np.stack(kw), np.stack(lg)


errors = {m: per_seed_errors(m) for m in models}
counts = np.bincount(inv, minlength=F).astype(float)
w = np.random.default_rng(0).multinomial(F, np.full(F, 1 / F), size=B).astype(float)
denom = w @ counts


def boot(model, which):
    """Bootstrap distribution (length B) of seed-averaged pooled error; `which` 0 = kW, 1 = log."""
    S = np.stack([np.bincount(inv, weights=e, minlength=F) for e in errors[model][which]])
    return ((w @ S.T) / denom[:, None]).mean(1)


def point(model, which):
    """Point estimate of the pooled error over all buses and seeds."""
    return errors[model][which].mean()


ci = lambda a: np.percentile(a, [2.5, 97.5])
print("\nper model (mean over seeds, 95% feeder-bootstrap CI)")
for m in models:
    (a, b), (c, d) = ci(boot(m, 0)), ci(boot(m, 1))
    print(f"  {m:14s} seeds={len(models[m])}  mae_kw {point(m, 0):.2f} [{a:.2f}, {b:.2f}]   mae_log {point(m, 1):.4f} [{c:.4f}, {d:.4f}]")
print("  (check: lgbm_tree should be about 9.03 kW and 0.0563)")

print("\npaired differences, GNN - lgbm_tree (negative = GNN better)")
for m in models:
    if m == "lgbm_tree":
        continue
    for name, which in (("mae_kw", 0), ("mae_log", 1)):
        d = boot(m, which) - boot("lgbm_tree", which)
        lo, hi = ci(d)
        print(f"  {m:14s} {name:8s} {point(m, which) - point('lgbm_tree', which):+.4g} [{lo:+.4g}, {hi:+.4g}]  P(GNN better)={(d < 0).mean():.3f}")
