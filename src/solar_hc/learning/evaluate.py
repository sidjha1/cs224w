"""Shared evaluation for every baseline: one prediction format, one scorer.

Any model (torch, PyG, LightGBM, a constant) writes a predictions file:

    predictions.csv.gz   columns: sample,node,y_pred[,y_true]

``sample`` is the sample directory relative to ``<dataset>/samples`` (for
example ``SFO_P1U_.../base_timeseries/season1_hour9``) and ``node`` is the node
index inside that sample's ``graph.pt``. The scorer requires a prediction for
every labeled node of the split it scores, so no model can skip hard buses.

Metrics pool all labeled nodes of a split. Confidence intervals resample whole
test *feeders* with replacement (cluster bootstrap): snapshots of one feeder are
strongly correlated, so resampling nodes or graphs would understate the noise.

    python -m solar_hc.learning.evaluate score runs/gcn_s0/predictions.csv.gz --model gcn --seed 0
    python -m solar_hc.learning.evaluate compare runs/sweep_s0/predictions.csv.gz runs/gcn_s0/predictions.csv.gz
    python -m solar_hc.learning.evaluate table
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

REPO = Path(__file__).resolve().parents[3]
def _default_dataset():
    """$SOLAR_HC_DATASET, else the frozen release, else the local corpus run."""
    import os
    if os.environ.get("SOLAR_HC_DATASET"):
        return Path(os.environ["SOLAR_HC_DATASET"])
    for candidate in (REPO / "data" / "training-corpus-2026-12-09", REPO / "training-corpus-2026-12-09"):
        if (candidate / "splits.json").exists():
            return candidate
    return REPO / "data" / "training_10h"


DEFAULT_DATASET = _default_dataset()
DEFAULT_RESULTS = REPO / "results"
DEFAULT_REQUESTS = (5.0, 10.0, 20.0, 50.0, 100.0)
DEPTH_BINS = ((0, 5), (6, 10), (11, 20), (21, 40), (41, 10**9))
SIZE_BINS = ((0, 19), (20, 99), (100, 499), (500, 10**9))
LABEL_BINS_KW = ((0, 50), (50, 200), (200, 1000), (1000, float("inf")))  # [low, high)
GROUPS = ("region", "environment", "scenario", "season", "hour", "depth_bin", "feeder_size_bin", "label_bin_kw")
HEADLINE = ("mae_kw", "rmse_kw", "mae_log", "within_20pct", "r2", "bias_kw")


def _bin(value, bins):
    for low, high in bins:
        if low <= value <= high:
            return f"{low}+" if high >= 10**9 else f"{low}-{high}"
    raise ValueError(value)


def sample_id(path):
    """Portable id: the part of a graph path after its ``samples`` directory."""
    parts = Path(path).parts
    if "samples" not in parts:
        raise ValueError(f"Graph path has no samples/ directory: {path}")
    i = len(parts) - 1 - parts[::-1].index("samples")
    return "/".join(parts[i + 1:-1])


@dataclass
class Index:
    """Every labeled node of the frozen dataset, plus per-sample metadata."""
    samples: list        # sample ids
    meta: list           # per-sample dict (feeder_id, split, region, ...)
    feeders: list        # feeder ids
    s: np.ndarray        # per node: sample index
    node: np.ndarray     # per node: node index inside graph.pt
    y: np.ndarray        # per node: HC label in kW
    depth: np.ndarray    # per node: tree depth
    feeder: np.ndarray   # per node: feeder index
    split: np.ndarray    # per node: "train" / "val" / "test"
    dataset_id: str
    root: Path
    splits_name: str = "release"

    def select(self, split, min_nodes=0):
        """Boolean node mask for one split (or ``"all"``), optionally only feeders
        with at least ``min_nodes`` buses (tiny feeders have extreme HC labels)."""
        mask = np.ones(len(self.y), bool) if split == "all" else self.split == split
        if min_nodes:
            sizes = np.array([m["node_count"] for m in self.meta])[self.s]
            mask &= sizes >= min_nodes
        return mask

    def group_values(self, group):
        """Group name of every labeled bus for a breakdown (label range, depth bin, region, ...)."""
        if group == "label_bin_kw":
            names = np.array([f"{lo}-{hi}" if hi != float("inf") else f"{lo}+" for lo, hi in LABEL_BINS_KW])
            edges = [hi for _, hi in LABEL_BINS_KW[:-1]]
            return names[np.searchsorted(edges, self.y, side="right")]
        if group == "depth_bin":
            return np.array([_bin(int(d), DEPTH_BINS) for d in self.depth])
        per_sample = np.array([str(m[group]) for m in self.meta])
        return per_sample[self.s]


def load_index(root=DEFAULT_DATASET, split_file=None):
    """Read graph.pt labels for the canonical graph list in training_config.json.

    ``split_file`` (e.g. configs/splits/holdout_GSO.json) replaces the release
    assignment; its "unused" feeders get split "unused" and are never scored.
    ``dataset_id`` always identifies the data (release splits + labels), and
    ``splits_name`` identifies the split used.
    """
    import torch
    root = Path(root).resolve()
    graphs = json.loads((root / "training_config.json").read_text())["graphs"]
    splits = json.loads((Path(split_file) if split_file else root / "splits.json").read_text())
    assignment = {f: k for k in ("train", "val", "test") for f in splits[k]}
    assignment.update({f: "unused" for f in splits.get("unused", [])})
    splits_name = Path(split_file).stem if split_file else "release"
    # Release archives carry per-sample metadata in the manifest, not sample.json.
    manifest = {}
    if (root / "dataset_manifest.json").exists():
        for entry in json.loads((root / "dataset_manifest.json").read_text())["samples"]:
            manifest[sample_id(entry["graph_path"])] = entry
    samples, meta, feeders, feeder_code = [], [], [], {}
    cols = {k: [] for k in ("s", "node", "y", "depth", "feeder")}
    for i, original in enumerate(graphs):
        sid = sample_id(original)
        directory = root / "samples" / sid
        data = torch.load(directory / "graph.pt", map_location="cpu", weights_only=True)
        info = manifest.get(sid) or json.loads((directory / "sample.json").read_text())
        fid = str(data["feeder_id"])
        if fid not in assignment:
            raise ValueError(f"Feeder {fid} missing from the split file ({splits_name})")
        if fid not in feeder_code:
            feeder_code[fid] = len(feeders)
            feeders.append(fid)
        nodes = torch.where(data["label_mask"].bool())[0]
        n = int(data["x"].shape[0])
        samples.append(sid)
        meta.append({"feeder_id": fid, "split": assignment[fid], "region": info["region"],
                     "environment": info.get("environment"), "scenario": info["scenario"],
                     "season": info["season"], "hour": info["hour"], "node_count": n,
                     "has_existing_pv": bool(info.get("existing_pv_kw")),
                     "feeder_size_bin": _bin(n, SIZE_BINS)})
        cols["s"].append(np.full(len(nodes), i, np.int64))
        cols["node"].append(nodes.numpy().astype(np.int64))
        cols["y"].append(data["y"][nodes].double().numpy())
        cols["depth"].append(data["depth"][nodes].numpy().astype(np.int64))
        cols["feeder"].append(np.full(len(nodes), feeder_code[fid], np.int64))
    arrays = {k: np.concatenate(v) for k, v in cols.items()}
    split = np.array([m["split"] for m in meta])[arrays["s"]]
    digest = hashlib.sha256((root / "splits.json").read_bytes())
    digest.update("\n".join(samples).encode())
    digest.update(np.round(arrays["y"], 4).tobytes())
    return Index(samples, meta, feeders, arrays["s"], arrays["node"], arrays["y"], arrays["depth"],
                 arrays["feeder"], split, digest.hexdigest()[:12], root, splits_name)


# --------------------------------------------------------------------------- predictions

def write_predictions(path, samples, nodes, y_pred, y_true=None):
    """Write the shared prediction format. ``samples`` are sample ids or graph paths."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = [sample_id(s) if "samples" in Path(str(s)).parts else str(s) for s in samples]
    with gzip.open(path, "wt", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample", "node", "y_pred"] + (["y_true"] if y_true is not None else []))
        for i, (s, n, p) in enumerate(zip(samples, nodes, y_pred)):
            writer.writerow([s, int(n), f"{float(p):.6g}"] + ([f"{float(y_true[i]):.6g}"] if y_true is not None else []))
    return path


def read_predictions(path):
    """Read a ``sample,node,y_pred[,y_true]`` CSV (optionally gzipped) into arrays."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if not rows or not {"sample", "node", "y_pred"} <= set(rows[0]):
        raise ValueError(f"{path}: expected columns sample,node,y_pred[,y_true]")
    has_truth = "y_true" in rows[0]
    return ([r["sample"] for r in rows], np.array([int(r["node"]) for r in rows]),
            np.array([float(r["y_pred"]) for r in rows]),
            np.array([float(r["y_true"]) for r in rows]) if has_truth else None)


def align(index, predictions, split, min_nodes=0):
    """Prediction per labeled node of ``split``; fails on missing nodes or stale labels."""
    samples, nodes, y_pred, y_true = predictions
    code = {s: i for i, s in enumerate(index.samples)}
    unknown = sorted({s for s in samples if s not in code})
    if unknown:
        raise ValueError(f"{len(unknown)} predicted samples are not in the dataset, e.g. {unknown[0]}")
    keys = np.array([code[s] for s in samples], np.int64) * 10**7 + nodes
    order = np.argsort(keys)
    keys, y_pred = keys[order], y_pred[order]
    if len(keys) > 1 and (np.diff(keys) == 0).any():
        raise ValueError("Duplicate (sample, node) predictions")
    mask = index.select(split, min_nodes)
    wanted = index.s[mask] * 10**7 + index.node[mask]
    pos = np.searchsorted(keys, wanted).clip(max=len(keys) - 1)
    found = keys[pos] == wanted
    if not found.all():
        raise ValueError(f"Missing predictions for {int((~found).sum())} of {len(wanted)} labeled {split} nodes")
    pred = y_pred[pos]
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite predictions")
    if y_true is not None:
        truth = y_true[order][pos]
        if not np.allclose(truth, index.y[mask], rtol=1e-3, atol=1e-2):
            raise ValueError("y_true in predictions disagrees with the dataset: wrong dataset version?")
    return pred, mask


# --------------------------------------------------------------------------- metrics

def _stat_names(requests):
    names = ["n", "sae", "sse", "sy", "syy", "slog", "within", "sbias"]
    for r in requests:
        names += [f"app_{r:g}", f"fapp_{r:g}", f"feas_{r:g}", f"miss_{r:g}"]
    return names


def feeder_stats(y, pred, feeder, n_feeders, requests=DEFAULT_REQUESTS):
    """Additive per-feeder sums; every reported metric is a function of these."""
    err = pred - y
    columns = [np.ones_like(y), np.abs(err), err**2, y, y**2,
               np.abs(np.log1p(np.clip(pred, 0, None)) - np.log1p(y)),
               (np.abs(err) <= 0.2 * y).astype(float), err]
    for r in requests:
        approved, feasible = pred >= r, y >= r
        columns += [approved, approved & ~feasible, feasible, ~approved & feasible]
    out = np.zeros((n_feeders, len(columns)))
    for j, column in enumerate(columns):
        out[:, j] = np.bincount(feeder, weights=np.asarray(column, float), minlength=n_feeders)
    return out


def metrics_from_stats(stats, requests=DEFAULT_REQUESTS):
    """Works on one row of totals or a (bootstrap, stats) matrix."""
    stats = np.atleast_2d(stats)
    col = {name: stats[:, j] for j, name in enumerate(_stat_names(requests))}
    with np.errstate(divide="ignore", invalid="ignore"):
        n = col["n"]
        out = {"mae_kw": col["sae"] / n, "rmse_kw": np.sqrt(col["sse"] / n),
               "mae_log": col["slog"] / n, "within_20pct": col["within"] / n, "bias_kw": col["sbias"] / n,
               "r2": 1 - col["sse"] / (col["syy"] - col["sy"] ** 2 / n)}
        for r in requests:
            out[f"false_approval_{r:g}kw"] = col[f"fapp_{r:g}"] / col[f"app_{r:g}"]
            out[f"missed_approval_{r:g}kw"] = col[f"miss_{r:g}"] / col[f"feas_{r:g}"]
    return out


def _bootstrap_weights(n_feeders, n_boot, seed):
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_feeders, np.full(n_feeders, 1 / n_feeders), size=n_boot).astype(float)


def _matmul(a, b):
    # macOS Accelerate BLAS raises spurious FP warnings on finite inputs.
    with np.errstate(all="ignore"):
        return a @ b


def _summarize(stats, weights, requests):
    point = {k: float(v[0]) for k, v in metrics_from_stats(stats.sum(0), requests).items()}
    boot = metrics_from_stats(_matmul(weights, stats), requests)
    out = {}
    for k, v in point.items():
        lo, hi = np.nanpercentile(boot[k], [2.5, 97.5]) if np.isfinite(boot[k]).any() else (np.nan, np.nan)
        out[k] = {"value": v, "ci95": [float(lo), float(hi)]}
    return out


def score(index, predictions, split="test", requests=DEFAULT_REQUESTS, n_boot=2000, seed=0, breakdowns=True,
          min_nodes=0):
    """Score predictions on every labeled bus of ``split``; the dict that is saved to ``results/``.

    Metrics are pooled over buses (not averaged per feeder). 95% CIs come from a bootstrap over
    feeders, because buses of one feeder are strongly correlated. With ``breakdowns`` the same
    metrics are reported per label range, depth, feeder size, environment and region.
    """
    pred, mask = align(index, predictions, split, min_nodes)
    y, feeder = index.y[mask], index.feeder[mask]
    present = np.unique(feeder)
    remap = np.full(len(index.feeders), -1)
    remap[present] = np.arange(len(present))
    local = remap[feeder]
    weights = _bootstrap_weights(len(present), n_boot, seed)
    stats = feeder_stats(y, pred, local, len(present), requests)
    report = {"split": split, "labeled_nodes": int(mask.sum()), "feeders": int(len(present)),
              "graphs": int(len(np.unique(index.s[mask]))), "dataset_id": index.dataset_id,
              "splits": index.splits_name,
              "min_feeder_nodes": min_nodes,
              "bootstrap": {"unit": "feeder", "replicates": n_boot, "seed": seed},
              "metrics": _summarize(stats, weights, requests),
              "medae_kw": float(np.median(np.abs(pred - y)))}
    if breakdowns:
        report["breakdowns"] = {}
        for group in GROUPS:
            values = index.group_values(group)[mask]
            report["breakdowns"][group] = {}
            for value in sorted(set(values)):
                sel = values == value
                g = feeder_stats(y[sel], pred[sel], local[sel], len(present), requests)
                summary = _summarize(g, weights, requests)
                report["breakdowns"][group][str(value)] = {
                    "labeled_nodes": int(sel.sum()), "feeders": int(len(np.unique(local[sel]))),
                    **{k: summary[k] for k in HEADLINE}}
    return report


def compare(index, predictions_a, predictions_b, split="test", requests=DEFAULT_REQUESTS, n_boot=2000, seed=0,
            min_nodes=0):
    """Paired feeder bootstrap of metric(A) - metric(B) on identical nodes."""
    pa, mask = align(index, predictions_a, split, min_nodes)
    pb, _ = align(index, predictions_b, split, min_nodes)
    y, feeder = index.y[mask], index.feeder[mask]
    present = np.unique(feeder)
    remap = np.full(len(index.feeders), -1)
    remap[present] = np.arange(len(present))
    local = remap[feeder]
    weights = _bootstrap_weights(len(present), n_boot, seed)
    sa, sb = (feeder_stats(y, p, local, len(present), requests) for p in (pa, pb))
    point_a, point_b = metrics_from_stats(sa.sum(0), requests), metrics_from_stats(sb.sum(0), requests)
    boot_a, boot_b = metrics_from_stats(_matmul(weights, sa), requests), metrics_from_stats(_matmul(weights, sb), requests)
    out = {}
    for k in (m for m in HEADLINE if m != "bias_kw"):
        diff = boot_a[k] - boot_b[k]
        lower_is_better = k not in ("within_20pct", "r2")
        a_better = diff < 0 if lower_is_better else diff > 0
        out[k] = {"a": float(point_a[k][0]), "b": float(point_b[k][0]),
                  "a_minus_b": float(point_a[k][0] - point_b[k][0]),
                  "ci95": [float(x) for x in np.nanpercentile(diff, [2.5, 97.5])],
                  "p_a_better": float(np.mean(a_better)), "lower_is_better": lower_is_better}
    return {"split": split, "min_feeder_nodes": min_nodes, "feeders": int(len(present)),
            "labeled_nodes": int(mask.sum()), "metrics": out}


# --------------------------------------------------------------------------- results registry

def _git():
    def run(*args):
        """Output of a git command, or None outside a git checkout."""
        try:
            return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return run("rev-parse", "--short", "HEAD"), bool(run("status", "--porcelain", "-uno"))


def record(report, model, seed, predictions_path, notes="", results_dir=DEFAULT_RESULTS):
    """One small JSON per scored run: conflict-free to commit from three machines."""
    commit, dirty = _git()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    entry = {"model": model, "seed": seed, "notes": notes, "scored_at": stamp, "git_commit": commit,
             "git_dirty": dirty, "predictions": str(predictions_path), **report}
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in model)
    subset = f"__min{report['min_feeder_nodes']}" if report.get("min_feeder_nodes") else ""
    scored = report.get("splits", "release")
    trained = report.get("trained_on", scored)
    subset = ((f"__{scored}" if scored != "release" else "")
              + (f"__trainedon_{trained}" if trained != scored else "") + subset)
    path = results_dir / f"{safe}__seed{seed}__{report['split']}{subset}__{stamp}.json"
    path.write_text(json.dumps(entry, indent=1))
    return path


def table(results_dir=DEFAULT_RESULTS, split="test", metrics=("mae_kw", "rmse_kw", "mae_log", "within_20pct", "false_approval_50kw"),
          min_nodes=0, splits="release"):
    """Mean +- std over seeds, using the latest scoring of each (model, seed, dataset)."""
    latest = {}
    for path in sorted(Path(results_dir).glob("*.json")):
        entry = json.loads(path.read_text())
        if (entry["split"] == split and entry.get("min_feeder_nodes", 0) == min_nodes
                and entry.get("splits", "release") == splits):
            trained = entry.get("trained_on", entry.get("splits", "release"))
            latest[(entry["model"], trained, entry["seed"], entry["dataset_id"])] = entry
    rows = {}
    for (model, trained, _, dataset), entry in latest.items():
        rows.setdefault((model, trained, dataset), []).append(entry)
    lines = [f"scored on: {splits}", "", "| model | trained on | dataset | seeds | " + " | ".join(metrics) + " |",
             "|" + "---|" * (4 + len(metrics))]
    for (model, trained, dataset), entries in sorted(rows.items(), key=lambda kv: np.mean([e["metrics"]["mae_kw"]["value"] for e in kv[1]])):
        cells = []
        for m in metrics:
            values = [e["metrics"][m]["value"] for e in entries if m in e["metrics"]]
            values = [v for v in values if v == v]
            if not values:
                cells.append("–")
            elif len(values) == 1:
                lo, hi = entries[0]["metrics"][m]["ci95"]
                cells.append(f"{values[0]:.3g} [{lo:.3g}, {hi:.3g}]")
            else:
                cells.append(f"{np.mean(values):.3g} ± {np.std(values, ddof=1):.2g}")
        lines.append(f"| {model} | {trained} | {dataset} | {len(entries)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- torch helper

def predict_tree_model(model, graphs, device="cpu", batch_size=32):
    """Predictions for FeederGraph objects from a TreeBatch model such as SweepGNN."""
    import torch
    from .data import collate_trees
    samples, nodes, preds, truth = [], [], [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(graphs), batch_size):
            chunk = graphs[start:start + batch_size]
            batch = collate_trees(chunk).to(device)
            out = model(batch).detach().cpu().double()
            offset = 0
            for graph in chunk:
                n = len(graph.x)
                labeled = torch.where(graph.label_mask)[0]
                samples += [sample_id(graph.path)] * len(labeled)
                nodes.append(labeled.numpy())
                preds.append(out[offset:offset + n][labeled].numpy())
                truth.append(graph.y[labeled].double().numpy())
                offset += n
    return samples, np.concatenate(nodes), np.concatenate(preds), np.concatenate(truth)


# --------------------------------------------------------------------------- CLI

def _print_report(report):
    m = report["metrics"]
    print(f"{report['split']}: {report['labeled_nodes']} labeled nodes, {report['graphs']} graphs, "
          f"{report['feeders']} feeders (dataset {report['dataset_id']}); 95% CI = feeder bootstrap")
    for k, v in m.items():
        print(f"  {k:24s} {v['value']:10.4g}   [{v['ci95'][0]:.4g}, {v['ci95'][1]:.4g}]")
    print(f"  {'medae_kw':24s} {report['medae_kw']:10.4g}")
    for group, values in report.get("breakdowns", {}).items():
        print(f"  by {group}: " + ", ".join(f"{k}={v['mae_kw']['value']:.3g}kW (n={v['labeled_nodes']})"
                                             for k, v in values.items()))


def main(argv=None):
    """Command line: ``score`` a predictions file, print the results ``table``, or ``compare`` two models."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--splits", help="Split file, e.g. configs/splits/holdout_GSO.json (default: release)")
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("score", help="Score one predictions file and record it")
    s.add_argument("predictions")
    s.add_argument("--model", required=True, help="Short name, e.g. gcn-4layer")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--split", default="test", choices=["train", "val", "test"])
    s.add_argument("--notes", default="")
    s.add_argument("--min-nodes", type=int, default=0, help="Only feeders with >= N buses (e.g. 20)")
    s.add_argument("--trained-on", help="Split the model was trained with (default: same as --splits). "
                                        "E.g. a release-trained model scored with --splits holdout_GSO_paired "
                                        "uses --trained-on release.")
    s.add_argument("--no-record", action="store_true", help="Print only (use while tuning on val)")
    c = sub.add_parser("compare", help="Paired feeder bootstrap: is A better than B?")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--split", default="test", choices=["train", "val", "test"])
    c.add_argument("--min-nodes", type=int, default=0)
    t = sub.add_parser("table", help="Results table, mean +- std over seeds")
    t.add_argument("--split", default="test")
    t.add_argument("--min-nodes", type=int, default=0)
    args = parser.parse_args(argv)
    if args.command == "table":
        print(table(args.results, args.split, min_nodes=args.min_nodes,
                    splits=Path(args.splits).stem if args.splits else "release"))
        return
    index = load_index(args.dataset, args.splits)
    if args.command == "score":
        report = score(index, read_predictions(args.predictions), args.split, min_nodes=args.min_nodes)
        report["trained_on"] = args.trained_on or index.splits_name.removesuffix("_paired")
        _print_report(report)
        tag = (f".{index.splits_name}" if index.splits_name != "release" else "") + (f".min{args.min_nodes}" if args.min_nodes else "")
        Path(str(args.predictions) + f".{args.split}{tag}.report.json").write_text(json.dumps(report, indent=1))
        if not args.no_record:
            print("recorded:", record(report, args.model, args.seed, args.predictions, args.notes, args.results))
    else:
        result = compare(index, read_predictions(args.a), read_predictions(args.b), args.split, min_nodes=args.min_nodes)
        print(f"A={args.a}\nB={args.b}\n{result['split']}: {result['feeders']} feeders, paired feeder bootstrap")
        for k, v in result["metrics"].items():
            print(f"  {k:14s} A={v['a']:.4g} B={v['b']:.4g} A-B={v['a_minus_b']:+.4g} "
                  f"[{v['ci95'][0]:+.4g}, {v['ci95'][1]:+.4g}]  P(A better)={v['p_a_better']:.3f}")


if __name__ == "__main__":
    main()
