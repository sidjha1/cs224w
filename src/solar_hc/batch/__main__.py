"""Command-line entry point for the bounded multi-feeder batch pilot.

Plans (or resumes) a batch described by a JSON settings file, runs one worker
subprocess per (feeder, scenario) job, and prints the batch summary. This is
the earlier, smaller-scale data path; the training corpus itself was produced
by ``solar_hc.corpus.run``.

Usage::

    PYTHONPATH=src python -m solar_hc.batch --config configs/multifeeder_pilot.json
    PYTHONPATH=src python -m solar_hc.batch --plan-only     # select feeders, write jobs, no runs
    PYTHONPATH=src python -m solar_hc.batch --retry-failed  # also rerun failed jobs
"""
import argparse
import json

from .runner import load_settings, run


def main():
    """Parse CLI flags, run (or plan) the batch and print its summary as JSON."""
    parser = argparse.ArgumentParser(description="Bounded SMART-DS multi-feeder pilot")
    parser.add_argument("--config", default="configs/multifeeder_pilot.json")
    parser.add_argument("--output-dir")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--max-jobs", type=int)
    args = parser.parse_args()
    if args.max_jobs is not None and args.max_jobs < 0:
        parser.error("--max-jobs must be nonnegative")
    summary = run(load_settings(args.config, args.output_dir), plan_only=args.plan_only,
                  retry_failed=args.retry_failed, max_jobs=args.max_jobs)
    print(json.dumps({key: value for key, value in summary.items() if key != "feeders"}, indent=2))


if __name__ == "__main__":
    main()
