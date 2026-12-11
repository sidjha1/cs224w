"""Download independent regional source queues; no labels or training are run.

Two modes:

* Standalone acquisition (``--config ... --region SFO``): walk a region's
  planned feeders, download topology and profiles for every scenario, check
  the feeder is a radial tree, and record downloaded/excluded per feeder.
* Live prefetch (``--run-config ... --region SFO``): started by
  ``solar_hc.corpus.run`` as a helper per region; it stays a few feeders ahead
  of the workers and fills the shared content-addressed source cache so
  workers spend their time simulating rather than downloading.
"""
import argparse
from pathlib import Path
import time
import traceback

from ..common import paths, read_json, write_json
from ..graph import extract_graph
from ..simulator import Simulator
from ..source import download
from .selection import create_plan, feeder_config, settings


GIB = 1024 ** 3
# Job statuses that mean a feeder no longer needs prefetching.
SKIP = ("complete", "partial_or_failed", "timeout", "failed", "running")


def run_prefetch(config_path, region):
    """Fill the shared source cache for the next queued feeders of a live run.

    Downloads go to a private staging tree (never the run's sources/), so the
    only shared state is the content-addressed cache that workers hardlink from.
    """
    import os
    import shutil
    from datetime import datetime
    config = settings(config_path)
    root = Path(config["output_dir"])
    lookahead = config.get("prefetch_lookahead", 3)
    reserve = config["minimum_free_bytes"] + 3 * GIB  # lookahead is only a few hundred MB
    supervisor = os.getppid()
    status_dir = root / "prefetch" / "status"
    status_dir.mkdir(parents=True, exist_ok=True)
    print("prefetcher", region, "lookahead", lookahead, flush=True)
    while os.getppid() == supervisor:
        try:
            state = read_json(root / "run_state.json")
            plan = read_json(root / "queue.json")
        except Exception:
            time.sleep(5)
            continue
        deadline = datetime.fromisoformat(state["deadline_at"]).timestamp() - config["finalization_seconds"]
        if time.time() >= deadline:
            break
        upcoming = [f for f in plan["regions"][region]
                    if state["jobs"].get(f["feeder_id"], {}).get("status") not in SKIP][:lookahead]
        todo = [f for f in upcoming if not (status_dir / f"{f['feeder_id']}.json").exists()]
        if not todo:
            time.sleep(10)
            continue
        if shutil.disk_usage(root).free < reserve:
            print(time.strftime("%H:%M:%S"), "disk below prefetch reserve; waiting", flush=True)
            time.sleep(60)
            continue
        feeder = todo[0]
        start = time.perf_counter()
        try:
            for scenario in config["scenarios"]:
                cfg = feeder_config(config, feeder, scenario)
                cfg.update(data_dir=str(root / "prefetch" / "staging" / scenario), deadline_epoch=deadline,
                           minimum_free_bytes=reserve, download_workers=config.get("prefetch_download_workers", 16))
                download(cfg, include_profiles=False)
                if scenario == "base_timeseries":
                    simulator = Simulator(cfg, topology_only=True)
                    extract_graph(simulator, {"loads": []})
                    del simulator
                download(cfg)
                shutil.rmtree(paths(cfg)[0], ignore_errors=True)  # cache keeps the hardlinked bytes
            result = {"status": "cached", "seconds": round(time.perf_counter() - start, 1)}
        except Exception as error:
            result = {"status": "error", "error": str(error)[:500], "seconds": round(time.perf_counter() - start, 1)}
            for scenario in config["scenarios"]:
                shutil.rmtree(root / "prefetch" / "staging" / scenario / "raw" / feeder["feeder_id"], ignore_errors=True)
        write_json(status_dir / f"{feeder['feeder_id']}.json", result)
        print(time.strftime("%H:%M:%S"), feeder["feeder_id"], result, flush=True)


def main():
    """CLI entry point: run live prefetch or standalone acquisition for one region."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/training_corpus.json")
    parser.add_argument("--run-config", help="Prefetch into the shared cache ahead of a live corpus run")
    parser.add_argument("--region", required=True)
    args = parser.parse_args()
    if args.run_config:
        return run_prefetch(args.run_config, args.region)
    config = settings(args.config)
    plan = create_plan(config)
    root = Path(config["output_dir"])
    for feeder in plan["regions"][args.region]:
        accepted = root / "region_status" / f"{args.region}.json"
        if accepted.exists() and read_json(accepted).get("accepted_feeders", 0) >= config["feeders_per_region"]:
            break
        directory = root / "acquisition" / feeder["feeder_id"]
        status_path = directory / "status.json"
        if status_path.exists() and read_json(status_path).get("status") in ("downloaded", "excluded"):
            continue
        start = time.perf_counter()
        write_json(status_path, {"status": "downloading", "feeder": feeder})
        try:
            for scenario in config["scenarios"]:
                cfg = feeder_config(config, feeder, scenario)
                download(cfg, include_profiles=False)
                if scenario == "base_timeseries":
                    simulator = Simulator(cfg, topology_only=True)
                    extract_graph(simulator, {"loads": []})
                    del simulator
                download(cfg)
                print(feeder["feeder_id"], scenario, "downloaded", flush=True)
            result = {"status": "downloaded", "feeder": feeder, "seconds": time.perf_counter() - start}
        except Exception as error:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "error.txt").write_text(traceback.format_exc())
            result = {"status": "excluded", "feeder": feeder, "seconds": time.perf_counter() - start,
                      "error": str(error)}
        write_json(status_path, result)
        print(feeder["feeder_id"], result["status"], flush=True)
    write_json(root / "acquisition" / f"{args.region}_done.json", {"done": True})


if __name__ == "__main__":
    main()
