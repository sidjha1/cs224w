#!/usr/bin/env python3
"""Move per-bus HC search traces out of labels.json into a gzipped side file.

Each labeled bus stores its full bisection trace (`trials`, ~20 KB/bus), which
makes labels.json ~1 MB per graph. Nothing in training or the corpus pipeline
reads the traces, so this keeps them losslessly in labels_trials.json.gz
({bus: trials}) and drops them from labels.json. Only samples whose feeder job
has finished are touched, so it is safe to run alongside a live corpus run.

    python3 scripts/archive_traces.py                  # one pass
    python3 scripts/archive_traces.py --watch 600      # repeat every 10 min
"""
import argparse
import gzip
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1] / "data" / "training_10h"


def atomic_write(path, data: bytes):
    """Write `data` to `path` via a temp file + rename so readers never see a partial file."""
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def one_pass(root):
    """Archive traces for every completed sample of every finished feeder job under `root`.

    Returns:
        (number of samples archived, bytes saved on disk).
    """
    try:
        jobs = json.loads((root / "run_state.json").read_text())["jobs"]
    except (OSError, ValueError):
        return 0, 0
    archived = saved = 0
    for feeder_dir in (root / "samples").iterdir():
        if jobs.get(feeder_dir.name, {}).get("status") in (None, "running"):
            continue  # a worker may still be writing this feeder's checkpoints
        for labels_path in feeder_dir.glob("*/*/labels.json"):
            sample = labels_path.parent / "sample.json"
            if not sample.exists() or json.loads(sample.read_text()).get("status") != "complete":
                continue
            checkpoint = json.loads(labels_path.read_text())
            traces = {bus: row.pop("trials") for bus, row in checkpoint["buses"].items() if "trials" in row}
            if not traces:
                continue
            side = labels_path.with_name("labels_trials.json.gz")
            if side.exists():  # merge with an earlier partial archive
                traces = {**json.loads(gzip.decompress(side.read_bytes())), **traces}
            blob = gzip.compress(json.dumps(traces, sort_keys=True).encode(), 6)
            # Verify the archive decodes to the same buses before dropping traces from labels.json.
            if json.loads(gzip.decompress(blob)).keys() != traces.keys():
                raise RuntimeError(f"Archive round-trip failed: {side}")
            before = labels_path.stat().st_size
            atomic_write(side, blob)
            atomic_write(labels_path, (json.dumps(checkpoint, indent=2, sort_keys=True) + "\n").encode())
            saved += before - labels_path.stat().st_size - len(blob)
            archived += 1
    return archived, saved


def main():
    """Parse CLI flags and run one pass, or loop forever with --watch."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--watch", type=float, help="Repeat every N seconds")
    args = parser.parse_args()
    while True:
        archived, saved = one_pass(args.root)
        print(time.strftime("%H:%M:%S"), f"archived {archived} samples, saved {saved / 1e6:.0f} MB", flush=True)
        if not args.watch:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
