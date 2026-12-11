#!/usr/bin/env python3
"""Write-up tables for GCN vs SweepGNN, built from results/*.json and sweep summaries.

Every number comes from a recorded test scoring (results/) or a sweep's
validation ranking (runs/release/<sweep>/summary.md). Records are picked by the
predictions file they scored, so superseded runs never mix in.

    python3 scripts/report_tables.py > docs/results_tables.md

Also a library: `pick`, HEADLINE, MODELS and REGIONS are reused by the plot/export scripts so
that every figure selects exactly the same runs as the tables. Records are loaded once, at
import time, into RECORDS.
"""
import json
from pathlib import Path
import re
import statistics

REPO = Path(__file__).resolve().parents[1]
RUNS = "runs/release"

# (label, model name in results/, run directory prefix for predictions, val sweep dir, run-name prefix)
HEADLINE = [
    ("Train median", "train-median", f"{RUNS}/median", None, None),
    ("Train depth-median", "train-depth-median", f"{RUNS}/depth-median", None, None),
    ("GCN (8 layers, admittance, log-L1)", "gcn-l8-admit-log", f"{RUNS}/gcn_main_final/main_s", "gcn_main_final", "main_s"),
    ("SweepGNN", "sweepgnn", f"{RUNS}/sweepgnn_main_final/main_s", "sweepgnn_main_final", "main_s"),
    ("SweepGNN, down sweep only", "sweepgnn-down-only-e300", f"{RUNS}/sweepgnn_down_final/down_only_s",
     "sweepgnn_down_final", "down_only_s"),
]
# Ablations share one protocol (150 epochs, patience 20); the reference is the original main runs.
ABLATIONS = [
    ("SweepGNN (reference: both sweeps, edge features, sum, h64)", "sweepgnn",
     [f"{RUNS}/sweep_sweepgnn/main_s"], [("sweep_sweepgnn", "main_s")]),
    ("down sweep only", "sweepgnn-down-only",
     [f"{RUNS}/sweep_sweepgnn/abl_down_only", f"{RUNS}/ablation_seeds_sweepgnn/abl_down_only"],
     [("sweep_sweepgnn", "abl_down_only"), ("ablation_seeds_sweepgnn", "abl_down_only")]),
    ("up sweep only", "sweepgnn-up-only",
     [f"{RUNS}/sweep_sweepgnn/abl_up_only", f"{RUNS}/ablation_seeds2_sweepgnn/abl_up_only",
      f"{RUNS}/ablation_seeds3_sweepgnn/abl_up_only"],
     [("sweep_sweepgnn", "abl_up_only"), ("ablation_seeds2_sweepgnn", "abl_up_only"),
      ("ablation_seeds3_sweepgnn", "abl_up_only")]),
    ("no edge features", "sweepgnn-no-edges",
     [f"{RUNS}/sweep_sweepgnn/abl_no_edges", f"{RUNS}/ablation_seeds2_sweepgnn/abl_no_edges"],
     [("sweep_sweepgnn", "abl_no_edges"), ("ablation_seeds2_sweepgnn", "abl_no_edges")]),
    ("mean aggregation", "sweepgnn-mean-agg",
     [f"{RUNS}/sweep_sweepgnn/abl_mean_agg", f"{RUNS}/ablation_seeds_sweepgnn/abl_mean_agg"],
     [("sweep_sweepgnn", "abl_mean_agg"), ("ablation_seeds_sweepgnn", "abl_mean_agg")]),
    ("hidden 32", "sweepgnn-h32",
     [f"{RUNS}/sweep_sweepgnn/abl_h32", f"{RUNS}/ablation_seeds2_sweepgnn/abl_h32"],
     [("sweep_sweepgnn", "abl_h32"), ("ablation_seeds2_sweepgnn", "abl_h32")]),
    ("hidden 128", "sweepgnn-h128",
     [f"{RUNS}/sweep_sweepgnn/abl_h128", f"{RUNS}/ablation_seeds_sweepgnn/abl_h128"],
     [("sweep_sweepgnn", "abl_h128"), ("ablation_seeds_sweepgnn", "abl_h128")]),
]
MODELS = [  # for holdout and scaling: (label, model, release run prefix, holdout run dir, scaling run dir)
    ("GCN", "gcn-l8-admit-log", f"{RUNS}/gcn_main_final/main_s", f"{RUNS}/gcn_holdout_final", f"{RUNS}/gcn_scale_final"),
    ("SweepGNN", "sweepgnn", f"{RUNS}/sweepgnn_main_final/main_s", f"{RUNS}/sweep_sweepgnn_final",
     f"{RUNS}/sweep_sweepgnn_final"),
    ("SweepGNN, down sweep only", "sweepgnn-down-only-e300", f"{RUNS}/sweepgnn_down_final/down_only_s",
     f"{RUNS}/sweepgnn_down_holdout_scale", f"{RUNS}/sweepgnn_down_holdout_scale"),
]
REGIONS = ("AUS", "GSO", "SFO")


def load_records():
    """Every results/*.json score record (written by `evaluate score`), tagged with its file name."""
    recs = []
    for path in sorted((REPO / "results").glob("*.json")):
        r = json.loads(path.read_text())
        r["_file"] = path.name
        recs.append(r)
    return recs


RECORDS = load_records()


def pick(model, prefixes, splits="release", trained_on=None, min_nodes=0):
    """Latest test record per seed for this model whose predictions file starts with one of the prefixes."""
    prefixes = [prefixes] if isinstance(prefixes, str) else prefixes
    trained_on = trained_on or splits.removesuffix("_paired")
    latest = {}
    for r in RECORDS:
        if (r["model"] == model and r["split"] == "test" and r.get("splits", "release") == splits
                and r.get("trained_on", r.get("splits", "release")) == trained_on
                and r.get("min_feeder_nodes", 0) == min_nodes
                and any(r["predictions"].startswith(p) for p in prefixes)):
            key = (r["predictions"], r["seed"])
            if key not in latest or r["scored_at"] > latest[key]["scored_at"]:
                latest[key] = r
    return list(latest.values())


def metric(records, name):
    """List of one metric's value across records (one per seed)."""
    return [r["metrics"][name]["value"] for r in records]


def fmt(values, digits=1):
    """'mean ± sample std' (or the single value) with `digits` decimals; '–' if nothing is defined."""
    values = [v for v in values if v == v]  # drop NaN (undefined rate, e.g. no approvals)
    if not values:
        return "–"
    m = statistics.mean(values)
    if len(values) == 1:
        return f"{m:.{digits}f}"
    return f"{m:.{digits}f} ± {statistics.stdev(values):.{digits}f}"


def val_runs(sweep, prefix):
    """{run: (mae_kw, mae_log, best_epoch)} from a sweep's validation summary."""
    path = REPO / RUNS / sweep / "summary.md"
    out = {}
    if not path.exists():
        return out
    header = None
    for line in path.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and cells[0] == "run":
            header = cells
            continue
        if header and len(cells) == len(header) and cells[0].startswith(prefix) and re.match(r"^[\d.]+$", cells[1]):
            row = dict(zip(header, cells))
            out[cells[0]] = (float(row["mae_kw"]), float(row["mae_log"]), row.get("best epoch"))
    return out


def val_values(pairs):
    """Validation MAE (kW) of every run matching any (sweep dir, run-name prefix) pair."""
    vals = {}
    for sweep, prefix in pairs:
        vals.update(val_runs(sweep, prefix))
    return [v[0] for v in vals.values()]


def headline():
    """Print the release-test table (val and test metrics per headline model)."""
    print("## Release test set (59 feeders)\n")
    print("Mean ± sample std over 3 seeds; a single number is one run (the medians are deterministic). Validation MAE is the model-selection metric; "
          "test was scored once per final run. Approval errors are for a 50 kW PV request.\n")
    print("| model | val MAE kW | test MAE kW | test MAE kW, feeders ≥20 buses | mae_log | within 20% | R² "
          "| false approval 50 kW | missed approval 50 kW |")
    print("|---|---|---|---|---|---|---|---|---|")
    for label, model, prefix, sweep, run_prefix in HEADLINE:
        recs = pick(model, prefix)
        val = val_values([(sweep, run_prefix)]) if sweep else []
        print(f"| {label} | {fmt(val)} | {fmt(metric(recs, 'mae_kw'))} "
              f"| {fmt(metric(pick(model, prefix, min_nodes=20), 'mae_kw'))} "
              f"| {fmt(metric(recs, 'mae_log'), 3)} | {fmt(metric(recs, 'within_20pct'), 3)} "
              f"| {fmt(metric(recs, 'r2'), 3)} | {fmt(metric(recs, 'false_approval_50kw'), 4)} "
              f"| {fmt(metric(recs, 'missed_approval_50kw'), 4)} |")
    print()


def ablations():
    """Print the SweepGNN ablation table plus the log-L1 vs kW-L1 loss comparison."""
    print("## SweepGNN ablations\n")
    print("All rows use the same protocol (max 150 epochs, patience 20, log-L1, batch 32); each row changes one "
          "thing from the reference. Mean ± sample std over seeds (column 2).\n")
    print("| variant | seeds | val MAE kW | test MAE kW | test mae_log | test within 20% |")
    print("|---|---|---|---|---|---|")
    for label, model, prefixes, sweeps in ablations_rows():
        recs = pick(model, prefixes)
        print(f"| {label} | {len(recs)} | {fmt(val_values(sweeps))} | {fmt(metric(recs, 'mae_kw'))} "
              f"| {fmt(metric(recs, 'mae_log'), 3)} | {fmt(metric(recs, 'within_20pct'), 3)} |")
    l1 = pick("sweepgnn-l1", f"{RUNS}/sweep_sweepgnn_final/main_l1_s0")
    ref = [r for r in pick("sweepgnn", f"{RUNS}/sweep_sweepgnn/main_s") if r["seed"] == 0]
    if l1 and ref:
        print(f"\nLoss (seed 0): log-L1 test MAE {ref[0]['metrics']['mae_kw']['value']:.1f} kW, "
              f"mae_log {ref[0]['metrics']['mae_log']['value']:.3f}; kW-L1 test MAE "
              f"{l1[0]['metrics']['mae_kw']['value']:.1f} kW, mae_log {l1[0]['metrics']['mae_log']['value']:.3f}.")
    print()


def ablations_rows():
    """Rows of the ablation table: (label, model, prediction prefixes, val sweep pairs)."""
    return ABLATIONS


def holdout():
    """Print the region-holdout table (all held-out feeders, and paired against the release model)."""
    print("## Region holdout\n")
    print("Train on two regions, test on the third. **All held-out feeders** = every feeder of the held-out "
          "region (train, val and test in the release split). **Paired** = only the region's release test "
          "feeders, scored for both the holdout model and the release model (trained with that region), so the "
          "gap is on identical feeders. Mean ± sample std over 3 seeds.\n")
    print("| held-out region | model | test MAE kW, all held-out feeders | paired: holdout model | "
          "paired: release model | gap (kW) |")
    print("|---|---|---|---|---|---|")
    for region in REGIONS:
        med = pick("train-median", f"{RUNS}/holdout/median_holdout_{region}", splits=f"holdout_{region}")
        print(f"| {region} | train median | {fmt(metric(med, 'mae_kw'))} | – | – | – |")
        for label, model, release_prefix, holdout_dir, _ in MODELS:
            prefix = f"{holdout_dir}/holdout_{region}_s"
            all_r = pick(model, prefix, splits=f"holdout_{region}")
            paired_h = pick(model, prefix, splits=f"holdout_{region}_paired")
            paired_r = pick(model, release_prefix, splits=f"holdout_{region}_paired", trained_on="release")
            gap = (statistics.mean(metric(paired_h, "mae_kw")) - statistics.mean(metric(paired_r, "mae_kw"))
                   if paired_h and paired_r else None)
            print(f"| {region} | {label} | {fmt(metric(all_r, 'mae_kw'))} | {fmt(metric(paired_h, 'mae_kw'))} "
                  f"| {fmt(metric(paired_r, 'mae_kw'))} | {'–' if gap is None else f'{gap:+.1f}'} |")
    print()


def scaling():
    """Print the data-scaling table (test MAE vs fraction of train feeders)."""
    print("## Data scaling\n")
    print("Train on a nested, region-stratified fraction of the release train feeders; val and test are the "
          "release sets. 100% is the headline model. Test MAE kW, mean ± sample std over 3 seeds.\n")
    print("| train fraction | train median | " + " | ".join(m[0] for m in MODELS) + " |")
    print("|---|---|" + "---|" * len(MODELS))
    for pct in (10, 25, 50, 100):
        cells = []
        med_prefix = f"{RUNS}/median" if pct == 100 else f"{RUNS}/scale/median_scale_{pct}"
        cells.append(fmt(metric(pick("train-median", med_prefix, trained_on=None if pct == 100 else f"scale_{pct}"),
                                "mae_kw")))
        for _, model, release_prefix, _, scale_dir in MODELS:
            if pct == 100:
                recs = pick(model, release_prefix)
            else:
                recs = pick(model, f"{scale_dir}/scale_{pct}_s", trained_on=f"scale_{pct}")
            cells.append(fmt(metric(recs, "mae_kw")))
        print(f"| {pct}% | " + " | ".join(cells) + " |")
    print()


BREAKDOWNS = [("label_bin_kw", ("0-50", "50-200", "200-1000", "1000+"), "true HC (kW)"),
              ("environment", ("rural", "urban", "industrial"), "environment"),
              ("region", REGIONS, "region"),
              ("depth_bin", ("0-5", "6-10", "11-20", "21-40", "41+"), "depth (hops from substation)")]


def breakdowns():
    """Print release-test MAE by label range, environment, region and depth for each headline model."""
    print("## Where the error is (release test, MAE kW, mean over 3 seeds)\n")
    models = [row for row in HEADLINE if row[3]]
    print("| group | " + " | ".join(label for label, *_ in models) + " | labeled nodes |")
    print("|---|" + "---|" * (len(models) + 1))
    for key, groups, name in BREAKDOWNS:
        for g in groups:
            cells, nodes = [], "–"
            for _, model, prefix, *_ in models:
                recs = [r for r in pick(model, prefix) if g in r["breakdowns"].get(key, {})]
                vals = [r["breakdowns"][key][g]["mae_kw"]["value"] for r in recs]
                cells.append(f"{statistics.mean(vals):.1f}" if vals else "–")
                if recs:
                    nodes = f"{recs[0]['breakdowns'][key][g]['labeled_nodes']:,}"
            print(f"| {name}: {g} | " + " | ".join(cells) + f" | {nodes} |")
    print()


def main():
    """Print every table as one markdown document."""
    print("# Results tables (generated by scripts/report_tables.py; do not edit by hand)\n")
    headline()
    breakdowns()
    ablations()
    holdout()
    scaling()


if __name__ == "__main__":
    main()
