"""Command-line entry point for the single-feeder labeling pipeline.

Usage (from the repo root)::

    PYTHONPATH=src python -m solar_hc.cli {download,prepare,label,run,validate} \
        [--config configs/sfo_pilot.json] [--data-dir DIR] [--max-buses N]

``download`` fetches the feeder's OpenDSS files, ``prepare`` builds the bus
graph and baseline snapshot, ``label`` runs the hosting-capacity search per
customer bus (checkpointed), ``run`` is label + export to ``graph.pt``, and
``validate`` re-solves each label's bracket on a fresh engine. Multi-feeder
corpora are produced by ``solar_hc.corpus.run`` instead, which reuses the
same modules.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import load_config


def main():
    """Parse arguments and dispatch to the requested pipeline stage."""
    parser = argparse.ArgumentParser(description="SMART-DS snapshot HC pilot")
    parser.add_argument("command", choices=["download", "prepare", "label", "run", "validate"])
    parser.add_argument("--config", default="configs/sfo_pilot.json")
    parser.add_argument("--data-dir", help="Use a separate experiment data directory, relative to the current directory")
    parser.add_argument("--max-buses", type=int, help="Process this many additional candidate buses, then checkpoint/export")
    args = parser.parse_args()
    if args.max_buses is not None and args.max_buses < 0:
        parser.error("--max-buses must be nonnegative")
    config = load_config(args.config)
    if args.data_dir:
        config["data_dir"] = str(Path(args.data_dir).resolve())
    if args.command == "download":
        from .source import download
        download(config)
    elif args.command == "prepare":
        from .pipeline import prepare
        _, _, graph, _ = prepare(config)
        print(json.dumps(graph["topology"], indent=2))
    elif args.command == "validate":
        from .validation import validate
        print(json.dumps(validate(config), indent=2))
    else:
        from .pipeline import label, run
        summary = (run if args.command == "run" else label)(config, max_buses=args.max_buses)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
