#!/usr/bin/env python3
"""Run a list of train_pyg configurations in parallel; rank them on *validation*.

    .venv/bin/python scripts/sweep.py configs/sweep_gcn.json --workers 3 --threads 3

The config is {"name": ..., "base": {flag: value}, "runs": {run_name: {flag: value}}}.
Each run trains into runs/release/<name>/<run_name>/ and is scored on val with the
shared scorer (nothing is recorded to results/). Finished runs are skipped, so the
sweep can be restarted. Results go to runs/release/<name>/summary.md (ranked by val MAE).
Test is never touched here: score the chosen config's seeds on test afterwards.
"""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from solar_hc.learning import evaluate as ev  # noqa: E402

COLUMNS = ("mae_kw", "mae_log", "within_20pct", "rmse_kw", "false_approval_20kw", "false_approval_50kw",
           "missed_approval_50kw")
MIN_NODES = 20  # also report without tiny feeders (< 20 buses), whose labels are extreme
SMALL_COLUMNS = ("mae_kw", "mae_log", "rmse_kw")


def flags(options):
    """{'hidden_dim': 64} -> ['--hidden-dim', '64'] for the train_pyg command line."""
    out = []
    for key, value in options.items():
        out += [f"--{key.replace('_', '-')}", str(value)]
    return out


def main():
    """Train every run of the sweep config in a thread pool, score each on val, keep summary.md current."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    spec = json.loads(Path(args.config).read_text())
    root = REPO / "runs" / "release" / spec["name"]
    root.mkdir(parents=True, exist_ok=True)
    indexes, results, lock = {}, {}, threading.Lock()

    def index_for(splits):
        """Cached evaluation index for a split file (None = release split); thread-safe."""
        # A run may set "splits" (e.g. configs/splits/holdout_GSO.json); score with the same file.
        with lock:
            if splits not in indexes:
                indexes[splits] = ev.load_index(split_file=str(REPO / splits) if splits else None)
            return indexes[splits]

    def write_summary():
        """Rewrite summary.md with all finished runs ranked by val MAE (call with `lock` held)."""
        rows = sorted(results.items(), key=lambda kv: kv[1].get("mae_kw", float("inf")))
        lines = [f"# {spec['name']}: validation ranking ({len(results)}/{len(spec['runs'])} runs)", "",
                 f"Columns marked ≥{MIN_NODES} exclude feeders with fewer than {MIN_NODES} buses.", "",
                 "| run | " + " | ".join(COLUMNS) + " | " + " | ".join(f"{c} ≥{MIN_NODES}" for c in SMALL_COLUMNS)
                 + " | best epoch | minutes | settings |",
                 "|" + "---|" * (len(COLUMNS) + len(SMALL_COLUMNS) + 4)]
        for name, r in rows:
            if "error" in r:
                lines.append(f"| {name} | FAILED: {r['error']} |")
                continue
            cells = [f"{r[c]:.4g}" if r.get(c) == r.get(c) else "–" for c in COLUMNS]
            cells += [f"{r['big'][c]:.4g}" for c in SMALL_COLUMNS]
            lines.append(f"| {name} | " + " | ".join(cells) + f" | {r['best_epoch']} | {r['minutes']:.1f} | "
                         + " ".join(f"{k}={v}" for k, v in r["settings"].items()) + " |")
        (root / "summary.md").write_text("\n".join(lines) + "\n")

    def run(name, options):
        """Train one run in a subprocess (unless its predictions exist), then score it on val."""
        out = root / name
        settings = {**spec.get("base", {}), **options}
        preds = out / "predictions.csv.gz"
        if not preds.exists():
            if out.exists():  # interrupted earlier: start that run over
                subprocess.run(["rm", "-rf", str(out)], check=True)
            python = [str(REPO / ".venv/bin/python"), "-W", "ignore", "-m"]
            if settings.get("trainer") == "sweepgnn":
                # SweepGNN: release training_config.json + --set overrides (batch_size, sweeps, ...).
                extra = {k: v for k, v in settings.items() if k not in ("trainer", "splits")}
                command = python + ["solar_hc.learning.train", "--config", str(ev.DEFAULT_DATASET / "training_config.json"),
                                    "--output-dir", str(out), "--threads", str(args.threads)]
                if settings.get("splits"):
                    command += ["--split-file", str(REPO / settings["splits"])]
                for key, value in extra.items():
                    command += ["--set", f"{key}={json.dumps(value)}"]
            else:
                command = python + ["solar_hc.learning.train_pyg", *flags(settings), "--threads", str(args.threads),
                                    "--out", str(out)]
            log = root / f"{name}.log"
            print(time.strftime("%H:%M:%S"), "start", name, flush=True)
            with log.open("w") as handle:
                code = subprocess.run(command, cwd=REPO, stdout=handle, stderr=subprocess.STDOUT,
                                      env={**os.environ, "PYTHONUNBUFFERED": "1"}).returncode
            if code != 0:
                tail = log.read_text().strip().splitlines()[-1:] or ["?"]
                with lock:
                    results[name] = {"error": f"exit {code}: {tail[0][:120]}"}
                    write_summary()
                print(time.strftime("%H:%M:%S"), "FAILED", name, tail[0][:200], flush=True)
                return
        index = index_for(settings.get("splits"))
        report = ev.score(index, ev.read_predictions(preds), "val", breakdowns=False, n_boot=500)
        summary = json.loads((out / "summary.json").read_text())
        summary.setdefault("best_epoch", summary.get("selected_epoch"))   # SweepGNN trainer field names
        summary.setdefault("seconds", summary.get("elapsed_seconds", 0))
        row = {k: report["metrics"][k]["value"] for k in COLUMNS}
        big = ev.score(index, ev.read_predictions(preds), "val", breakdowns=False, n_boot=200, min_nodes=MIN_NODES)
        row["big"] = {k: big["metrics"][k]["value"] for k in SMALL_COLUMNS}
        row.update(best_epoch=summary["best_epoch"], minutes=summary["seconds"] / 60, settings=settings)
        with lock:
            results[name] = row
            write_summary()
        print(time.strftime("%H:%M:%S"), "done", name, f"val MAE {row['mae_kw']:.2f} kW, mae_log {row['mae_log']:.3f}",
              f"({row['minutes']:.1f} min)", flush=True)

    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        for future in [pool.submit(run, n, o) for n, o in spec["runs"].items()]:
            future.result()
    print(f"summary: {root / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
