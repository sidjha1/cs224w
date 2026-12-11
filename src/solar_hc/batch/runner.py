"""Plan, resume and report a small sequential multi-feeder experiment.

This is the batch-pilot driver behind ``python -m solar_hc.batch``. ``plan``
selects feeders and writes one ``job.json`` per (feeder, scenario); ``run``
executes pending jobs one at a time, each in an isolated
``solar_hc.batch.worker`` subprocess with a wall-clock timeout; ``report``
summarizes outcomes into report.csv/report.json and writes a dataset manifest,
feeder-level splits and a training config for the usable graphs. All state
lives in ``<output_dir>/batch.json``, so an interrupted run can be resumed.
"""
from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from ..common import digest, load_config, read_json, sha256, write_json
from ..pipeline import split_feeders
from .inventory import choose_feeders


def load_settings(path, output_dir=None):
    """Read and validate batch settings, resolving paths relative to the file.

    Args:
        path: Batch settings JSON (e.g. configs/multifeeder_pilot.json).
        output_dir: Optional override for the settings' ``output_dir``.

    Returns:
        The settings dict with absolute ``template_config``, ``inventory_dir``
        and ``output_dir``.

    Raises:
        ValueError: On non-positive limits, bad stratum names or unsupported
            SMART-DS scenario names.
    """
    path = Path(path).resolve()
    settings = read_json(path)
    for key in ("template_config", "inventory_dir"):
        settings[key] = str((path.parent / settings[key]).resolve())
    settings["output_dir"] = str(Path(output_dir).resolve() if output_dir else (path.parent / settings["output_dir"]).resolve())
    for key in ("validation_buses_per_feeder", "max_snapshot_attempts"):
        if not isinstance(settings[key], int) or settings[key] < 1:
            raise ValueError(f"{key} must be positive")
    if settings["max_buses_per_feeder"] is not None and (not isinstance(settings["max_buses_per_feeder"], int) or settings["max_buses_per_feeder"] < 1):
        raise ValueError("max_buses_per_feeder must be null or positive")
    if settings["timeout_seconds_per_feeder"] <= 0:
        raise ValueError("Feeder timeout must be positive")
    if not isinstance(settings.get("download_workers", 6), int) or not 1 <= settings.get("download_workers", 6) <= 32:
        raise ValueError("download_workers must be between 1 and 32")
    names = [item["name"] for item in settings["strata"]]
    if len(set(names)) != len(names) or any(not re.fullmatch(r"[a-z0-9-]+", name) for name in names):
        raise ValueError("Stratum names must be unique lowercase identifiers")
    for scenario in settings["scenarios"]:
        if not re.fullmatch(r"base_timeseries|solar_(low|medium|high|extreme)_batteries_none_timeseries", scenario):
            raise ValueError(f"Unsupported batch scenario: {scenario}")
    if not settings["scenarios"] or len(set(settings["scenarios"])) != len(settings["scenarios"]):
        raise ValueError("Provide distinct scenarios")
    return settings


def code_identity():
    """Return SHA256s of the core solar_hc modules, used to fingerprint a batch.

    A batch refuses to resume if the curation code changed (see ``plan``).
    """
    return {path.name: sha256(path) for path in sorted(Path(__file__).parent.parent.glob("*.py"))}


def plan(settings):
    """Create (or reload) the batch manifest and per-job files.

    The manifest fingerprint covers the settings, template config and
    curation-code hashes. If ``batch.json`` exists with a different
    fingerprint, the run is refused so results from different code or
    settings never mix in one output directory.

    Args:
        settings: Validated settings from ``load_settings``.

    Returns:
        The manifest dict: fingerprint, settings and a ``jobs`` list with one
        pending entry per (feeder, scenario).
    """
    root = Path(settings["output_dir"])
    root.mkdir(parents=True, exist_ok=True)
    template = load_config(settings["template_config"])
    identity = digest({"settings": settings, "template": template, "curation_code": code_identity(),
                       "sampling": "depth_stratified_v1"})
    manifest_path = root / "batch.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["fingerprint"] != identity:
            raise ValueError("Batch settings or curation code changed. Choose a new --output-dir.")
        return manifest
    selection = choose_feeders(settings)
    write_json(root / "selection.json", selection)
    jobs = []
    # One job per (feeder, scenario): the PV scenarios reuse the base feeder
    # and only swap the scenario directory in the Master.dss key.
    for feeder in selection["feeders"]:
        for scenario in settings["scenarios"]:
            job_id = feeder["stratum"] + "__" + scenario
            config = {**template, "source_prefix": feeder["source_prefix"],
                      "master_key": feeder["base_master_key"].replace("scenarios/base_timeseries/", f"scenarios/{scenario}/", 1),
                      "feeder_id": feeder["feeder_id"], "data_dir": str(root / "datasets" / scenario),
                      "shared_cache_dir": str(root.parent / "smartds_source_cache"),
                      "download_workers": settings.get("download_workers", 6),
                      "reuse_http_connections": settings.get("reuse_http_connections", False),
                      "max_snapshot_attempts": settings["max_snapshot_attempts"]}
            job = {"job_id": job_id, "metadata": {**feeder, "scenario": scenario},
                   "curation_config": config, "max_buses": settings["max_buses_per_feeder"],
                   "validation_buses": settings["validation_buses_per_feeder"], "seed": settings["seed"]}
            write_json(root / "jobs" / job_id / "job.json", job)
            jobs.append({"job_id": job_id, "metadata": job["metadata"], "status": "pending", "attempts": []})
    manifest = {"fingerprint": identity, "settings": settings, "created_at": datetime.now(timezone.utc).isoformat(),
                "curation_code": code_identity(), "jobs": jobs}
    write_json(manifest_path, manifest)
    return manifest


def storage_usage(root, *extra_roots):
    """Measure disk use of one or more directory trees.

    Args:
        root: Directory to scan recursively.
        *extra_roots: Further directories included in the same totals.

    Returns:
        Dict of byte counts: ``logical_file_bytes`` (sum of file sizes),
        ``unique_file_bytes`` (hardlinked files counted once) and
        ``allocated_file_bytes`` (on-disk blocks of unique files).
    """
    logical, allocated, unique_bytes, seen = 0, 0, 0, set()
    for path in (path for directory in (root, *extra_roots) for path in directory.rglob("*")):
        if not path.is_file():
            continue
        stat = path.stat()
        logical += stat.st_size
        key = stat.st_dev, stat.st_ino  # identifies hardlinks to the same bytes
        if key not in seen:
            unique_bytes += stat.st_size
            allocated += getattr(stat, "st_blocks", 0) * 512
            seen.add(key)
    return {"logical_file_bytes": logical, "unique_file_bytes": unique_bytes, "allocated_file_bytes": allocated}


def report(manifest):
    """Summarize a batch and write its derived outputs.

    Writes ``report.csv`` (one row per job with status, label counts and
    stage timings in seconds), ``dataset_manifest.json`` (usable graphs),
    ``splits.json`` (feeder-level train/val/test), ``training_config.json``
    (configs/sweepgnn.json pointed at the usable graphs) and ``report.json``.

    Args:
        manifest: Batch manifest from ``plan``/``run``.

    Returns:
        The summary dict that is also written to ``report.json``.
    """
    root = Path(manifest["settings"]["output_dir"])
    rows, usable = [], []
    statuses = Counter()
    for entry in manifest["jobs"]:
        result = entry.get("result", {})
        metadata, summary = entry["metadata"], result.get("summary", {})
        timings = result.get("timings_seconds", {})
        statuses[entry["status"]] += 1
        wall = sum(attempt.get("wall_seconds", 0) for attempt in entry["attempts"])
        row = {"job_id": entry["job_id"], "region": metadata["region"], "environment": metadata["environment"],
               "size_group": metadata["size_group"], "source_customers": metadata["source_customers"],
               "status": entry["status"], "nodes": result.get("topology", {}).get("node_count"),
               "candidate_buses": summary.get("candidate_buses"), "processed_buses": summary.get("processed_buses"),
               "valid_labels": summary.get("valid_labels"), "validated_buses": result.get("validation", {}).get("validated_buses"),
               "attempt_wall_seconds": wall, "profile_download_seconds": timings.get("profile_download"),
               "snapshot_and_graph_seconds": timings.get("snapshot_and_graph"),
               "label_and_export_seconds": timings.get("label_and_export"),
               "validation_seconds": timings.get("independent_validation"),
               "search_seconds": summary.get("total_label_seconds"), "power_flow_solves": summary.get("total_power_flow_solves"),
               "peak_rss_bytes": result.get("peak_rss_bytes"), "error": result.get("error", {}).get("message")}
        row["failed_stage"] = result.get("failed_stage")
        row["estimated_all_bus_search_seconds"] = (
            summary["total_label_seconds"] * summary["candidate_buses"] / summary["processed_buses"]
            if summary.get("processed_buses") and summary.get("total_label_seconds") is not None else None)
        rows.append(row)
        if result.get("usable"):
            usable.append({"feeder_id": metadata["feeder_id"], "scenario": metadata["scenario"],
                           "snapshot_id": result["snapshot_id"], "graph_path": result["graph_path"],
                           "graph_sha256": sha256(result["graph_path"]), "valid_labels": summary["valid_labels"],
                           "all_customer_buses_labeled": summary["pending_buses"] == 0})
    if rows:
        with (root / "report.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_json(root / "dataset_manifest.json", {"graphs": usable, "feature_schema_version": 2,
                                               "label_sampling": "bounded depth-stratified customer sample; label_mask identifies valid labels"})
    write_json(root / "splits.json", split_feeders([item["feeder_id"] for item in usable], manifest["settings"]["seed"]))
    training_defaults = Path(__file__).resolve().parents[3] / "configs" / "sweepgnn.json"
    if usable and training_defaults.exists():
        training_config = read_json(training_defaults)
        training_config.update(graphs=[item["graph_path"] for item in usable],
                               split_file=str(root / "splits.json"), output_dir=str(root / "training"))
        write_json(root / "training_config.json", training_config)
    summary = {"selected_jobs": len(rows), "statuses": dict(statuses), "usable_graphs": len(usable),
               "valid_labels": sum(item["valid_labels"] for item in usable),
               "worker_wall_seconds_including_failed_attempts": sum(row["attempt_wall_seconds"] for row in rows),
               "driver_sessions": manifest.get("sessions", []), "storage": storage_usage(root),
               "batch_and_shared_cache_storage": storage_usage(root, root.parent / "smartds_source_cache"),
               "scope": {"release": "SMART-DS v1.0/2016", "scenarios": manifest["settings"].get("scenarios", ["base_timeseries"]),
                         "selection": "size/environment strata; metadata-loop-free candidates only"},
               "timing_note": "Wall time includes process startup, downloads, preparation, labeling, exports and sampled validation. Search-only time excludes those overheads. Resumed attempts can use cached files.",
               "estimate_note": "Per-feeder all-bus search estimates scale observed search time by candidate/processed buses; they exclude preparation, downloads, exports and validation and assume the sampled buses are representative.",
               "feeders": rows}
    write_json(root / "report.json", summary)
    return summary


def run(settings, plan_only=False, retry_failed=False, max_jobs=None):
    """Run pending batch jobs sequentially, one worker subprocess per job.

    A PID lock file prevents two drivers on the same output directory (a
    stale lock from a dead process is removed). Each worker gets
    ``timeout_seconds_per_feeder``; on timeout or Ctrl-C its whole process
    group is terminated. The manifest and report are rewritten after every
    job so progress survives interruption.

    Args:
        settings: Validated settings from ``load_settings``.
        plan_only: Only plan and report; run no jobs.
        retry_failed: Also rerun jobs whose last status was a failure.
        max_jobs: Optional cap on jobs started in this session.

    Returns:
        The final ``report`` summary.
    """
    start = time.perf_counter()
    manifest = plan(settings)
    root = Path(settings["output_dir"])
    if plan_only:
        return report(manifest)
    lock = root / "batch.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        pid = int(lock.read_text())
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            lock.unlink()
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        else:
            raise RuntimeError(f"Batch is already running (PID {pid})")
    with os.fdopen(descriptor, "w") as handle:
        handle.write(str(os.getpid()))
    session = {"started_at": datetime.now(timezone.utc).isoformat()}
    manifest.setdefault("sessions", []).append(session)
    count, process = 0, None
    try:
        for entry in manifest["jobs"]:
            if max_jobs is not None and count >= max_jobs:
                break
            # Always (re)run unfinished jobs; rerun failures only on request.
            if entry["status"] not in ("pending", "running", "interrupted") and not (retry_failed and entry["status"] not in ("complete", "sample_complete")):
                continue
            directory = root / "jobs" / entry["job_id"]
            attempt = {"id": f"{entry['job_id']}:{len(entry['attempts']) + 1}",
                       "started_at": datetime.now(timezone.utc).isoformat()}
            entry["attempts"].append(attempt)
            entry["status"] = "running"
            write_json(root / "batch.json", manifest)
            print(f"Starting {entry['job_id']} ({entry['metadata']['source_customers']} source customers)", flush=True)
            job_start = time.perf_counter()
            with (directory / "process.log").open("a") as log:
                process = subprocess.Popen([sys.executable, "-m", "solar_hc.batch.worker", str(directory / "job.json"),
                                            "--attempt-id", attempt["id"]], stdout=log, stderr=log, start_new_session=True)
                last_stage = None
                try:
                    while process.poll() is None:
                        elapsed = time.perf_counter() - job_start
                        if elapsed > settings["timeout_seconds_per_feeder"]:
                            raise subprocess.TimeoutExpired(process.args, elapsed)
                        progress_path = directory / "progress.json"
                        if progress_path.exists():
                            progress = read_json(progress_path)
                            if progress.get("attempt_id") == attempt["id"] and progress["stage"] != last_stage:
                                last_stage = progress["stage"]
                                print(f"  {entry['job_id']}: {last_stage}", flush=True)
                        time.sleep(1)
                    path = directory / "result.json"
                    result = read_json(path) if path.exists() else {}
                    if result.get("attempt_id") != attempt["id"]:
                        result = {"status": "worker_failed", "usable": False,
                                  "error": {"message": f"Worker exited {process.returncode} without a result; see process.log"}}
                except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    result = {"status": "timed_out" if isinstance(error, subprocess.TimeoutExpired) else "interrupted",
                              "usable": False, "failed_stage": last_stage,
                              "error": {"message": str(error) or "Interrupted by user"}}
                    entry["result"] = result
                    entry["status"] = result["status"]
                    if isinstance(error, KeyboardInterrupt):
                        raise
                finally:
                    attempt["wall_seconds"] = time.perf_counter() - job_start
                    process = None
            entry["result"], entry["status"] = result, result["status"]
            attempt["status"] = entry["status"]
            attempt["result"] = result
            count += 1
            write_json(root / "batch.json", manifest)
            report(manifest)
            print(f"Finished {entry['job_id']}: {entry['status']} in {attempt['wall_seconds']:.1f}s", flush=True)
    finally:
        session["elapsed_seconds"] = time.perf_counter() - start
        write_json(root / "batch.json", manifest)
        lock.unlink(missing_ok=True)
    return report(manifest)
