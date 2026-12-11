"""Deadline-bound, resumable multi-region SMART-DS dataset production.

One process per region owns downloads and native DSS engines. The supervisor
publishes only validated graph samples, including while acquisition continues.

Process layout:

* ``supervise`` (the default mode) owns the run: it builds the feeder queue,
  starts one ``--worker`` subprocess per region at a time, enforces the
  per-worker timeout and the global deadline, starts the ``prefetch`` helpers,
  and every 30 s republishes ``dataset_manifest.json``, ``splits.json`` and
  ``summary.json`` from the validated samples on disk.
* ``produce`` (``--worker job.json``) handles one feeder: for each PV scenario
  and each seasonal snapshot slot it finds a feasible baseline, extracts the
  graph, labels a bus sample with the hosting-capacity search, exports
  ``graph.pt``, and validates it in a separate OpenDSS context. Every step is
  checkpointed, so a killed worker resumes where it stopped.

Usage::

    PYTHONPATH=src python -m solar_hc.corpus.run --config configs/corpus_10h.json
    PYTHONPATH=src python -m solar_hc.corpus.run --config ... --hours 2   # resume with more time
    PYTHONPATH=src python -m solar_hc.corpus.run --config ... --status    # print summary.json
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import gc
import hashlib
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

from ..common import digest, read_json, sha256, write_json
from .selection import create_plan, feeder_config, settings


def utc():
    """Current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def identity(config):
    """Fingerprint the run settings, excluding start/deadline timestamps.

    Settings only: code edits must not block resuming a long run.
    """
    return digest({"settings": {k: v for k, v in config.items() if k not in ("started_at", "deadline_at")}})


def seed_cache(root):
    """Reuse verified prior experiments without modifying their files."""
    cache = root.parent / "smartds_source_cache"
    cache.mkdir(parents=True, exist_ok=True)
    manifests = list(root.parent.glob("*/raw/*/manifest.json"))
    manifests += list(root.parent.glob("raw/*/manifest.json"))
    manifests += list(root.parent.glob("*/sources/*/raw/*/manifest.json"))
    manifests += list(root.parent.glob("*/datasets/*/raw/*/manifest.json"))
    count = 0
    for path in manifests:
        source = read_json(path)
        for key, record in source.get("files", {}).items():
            name = hashlib.sha256((source["source_prefix"] + key).encode()).hexdigest()
            target, meta = cache / name, cache / (name + ".json")
            if target.exists() and meta.exists():
                continue
            original = path.parent / key
            if not original.is_file() or sha256(original) != record["sha256"]:
                continue
            temporary = target.with_suffix(".part")
            temporary.unlink(missing_ok=True)
            try:
                temporary.hardlink_to(original)
            except OSError:
                shutil.copyfile(original, temporary)
            temporary.replace(target)
            write_json(meta, record)
            count += 1
    return count


def queue_order(plan, root):
    """Reorder each region's queue so feeders already downloaded run first.

    Finish cached topology/profile investments first. Remaining queues keep
    the plan's order (environment/size strata round-robin, ascending customer
    count per stratum); the sort is stable.

    Args:
        plan: Plan from ``selection.create_plan`` (modified in place).
        root: Run output directory; sibling experiment directories are
            scanned for complete raw downloads.

    Returns:
        The reordered plan.
    """
    cached = set()
    for path in (list(root.parent.glob("*/raw/*/manifest.json")) + list(root.parent.glob("raw/*/manifest.json"))
                 + list(root.parent.glob("*/datasets/*/raw/*/manifest.json"))):
        data = read_json(path)
        if data.get("includes_profiles", True):
            cached.add(path.parent.name)
    for region, feeders in plan["regions"].items():
        plan["regions"][region] = sorted(feeders, key=lambda f: f["feeder_id"] not in cached)
    return plan


def validate_sample(simulator, snapshot, labels, cfg, graph_path):
    """Check an exported sample against its labels and re-solve a few boundaries.

    Verifies that ``graph.pt`` has exactly one masked target per valid label,
    that each target equals ``hc_kw``, and that every bracket satisfies
    0 <= hc_kw < upper_bound_kw <= ceiling_kw with width <= tolerance_kw.
    Then, for the lowest, median and highest HC bus, it re-applies the saved
    snapshot in a separate simulator and confirms ``hc_kw`` is feasible and
    ``upper_bound_kw`` is not.

    Args:
        simulator: A ``Simulator`` distinct from the one used for labeling.
        snapshot: Saved snapshot dict.
        labels: {bus: search result} from ``search.find_capacity``.
        cfg: Feeder config (``ceiling_kw``, ``tolerance_kw``).
        graph_path: Path to the exported graph.pt.

    Returns:
        Validation record with the number of valid labels and the re-solved checks.

    Raises:
        ValueError: On any mismatch.
    """
    from ..learning.data import load_graph
    loaded = load_graph(graph_path)
    valid = sorted([(bus, row) for bus, row in labels.items() if row["status"] == "ok"],
                   key=lambda pair: (pair[1]["hc_kw"], pair[0]))
    if int(loaded.label_mask.sum()) != len(valid):
        raise ValueError("Label mask count mismatch")
    import torch
    tensor = torch.load(graph_path, map_location="cpu", weights_only=True)
    ids = {name: index for index, name in enumerate(tensor["bus_names"])}
    for bus, row in valid:
        low, high = row["hc_kw"], row["upper_bound_kw"]
        if not 0 <= low < high <= cfg["ceiling_kw"] or high - low > cfg["tolerance_kw"] + 1e-8:
            raise ValueError(f"Invalid bracket: {bus}")
        if not tensor["label_mask"][ids[bus]] or abs(float(tensor["y"][ids[bus]]) - low) > 1e-4:
            raise ValueError(f"Exported target mismatch: {bus}")
    # Low/median/high HC boundaries, independently re-solved in another engine.
    checks = {}
    for index in sorted({0, len(valid) // 2, len(valid) - 1}) if valid else []:
        bus, row = valid[index]
        simulator.apply_snapshot(deepcopy(snapshot))
        if simulator.baseline["status"] != "ok" or not simulator.baseline["feasible"]:
            raise ValueError("Independent baseline validation failed")
        simulator.set_injection_bus(bus)
        lower = simulator.evaluate(row["hc_kw"])
        upper = simulator.evaluate(row["upper_bound_kw"])
        if lower["status"] != "ok" or not lower["feasible"] or upper["status"] != "ok" or upper["feasible"]:
            raise ValueError(f"Independent boundary validation failed: {bus}")
        checks[bus] = {"lower": lower, "upper": upper}
    return {"status": "ok", "valid_labels": len(valid), "checked_buses": len(checks),
            "method": "all tensor targets/brackets; low/median/high boundaries in separate DSS context with saved baseline state",
            "checks": checks}


def produce(job_path):
    """Worker entry point: label and export every snapshot of one feeder.

    Reads ``job.json`` (config, feeder, deadline). For each scenario it
    downloads sources, checks the topology is a tree, captures the scheduled
    profile points, and for each slot: picks the first baseline-feasible
    alternative (or records ``excluded_baseline``), extracts the graph, runs
    the HC search on a depth-stratified bus sample with per-bus checkpoints,
    exports graph.pt, and validates it. A slot's ``sample.json`` records the
    outcome. When everything succeeds the sources are compacted for replay.

    Args:
        job_path: Path to the job.json written by ``supervise``.
    """
    import torch
    torch.set_num_threads(1)
    from ..batch.worker import sample_buses
    from ..export import export_graph
    from ..graph import extract_graph
    from ..search import find_capacity
    from ..simulator import Simulator
    from ..source import download
    from .snapshots import capture_profiles, point, schedule

    job = read_json(job_path)
    if job.get("supervisor_pid"):
        import threading
        def watch_parent():
            """Exit if the supervisor dies, so no orphan worker keeps running."""
            while True:
                if os.getppid() != job["supervisor_pid"]:
                    os._exit(75)  # Atomic checkpoints survive a killed supervisor.
                time.sleep(2)
        threading.Thread(target=watch_parent, daemon=True).start()
    config, feeder = job["config"], job["feeder"]
    root, directory = Path(config["output_dir"]), job_path.parent
    deadline = job["deadline_epoch"]
    errors, accepted = [], 0

    def progress(stage, **extra):
        """Write the current stage to progress.json for monitoring."""
        write_json(directory / "progress.json", {"updated_at": utc(), "stage": stage,
                                                "feeder_id": feeder["feeder_id"], **extra})

    def remaining():
        """Raise TimeoutError once the worker deadline has passed."""
        if time.time() >= deadline:
            raise TimeoutError("Worker deadline reached; checkpoints retained")

    for scenario in config["scenarios"]:
        remaining()
        cfg = feeder_config(config, feeder, scenario)
        cfg.update(deadline_epoch=deadline, minimum_free_bytes=config["minimum_free_bytes"])
        try:
            progress("topology_download", scenario=scenario)
            source = download(cfg, include_profiles=False)
            preflight = Simulator(cfg, topology_only=True)
            extract_graph(preflight, {"loads": []})
            del preflight
            gc.collect()
            progress("profile_download", scenario=scenario)
            source = download(cfg)
            remaining()
            progress("compile", scenario=scenario)
            simulator = Simulator(cfg)
            initial_controls = simulator.control_state()
            slots = schedule(config, feeder["feeder_id"])
            indices = sorted({i for slot in slots for i in slot["indices"]})
            shapes, pv_points = capture_profiles(simulator, indices)
            verifier = None
            source_hash = digest(source)
            for slot in slots:
                remaining()
                output = root / "samples" / feeder["feeder_id"] / scenario / slot["slot"]
                finished = output / "sample.json"
                if finished.exists() and read_json(finished).get("status") in ("complete", "excluded_baseline", "no_valid_labels", "failed_validation"):
                    continue
                output.mkdir(parents=True, exist_ok=True)
                progress("baseline", scenario=scenario, slot=slot["slot"])
                snapshot_path = output / "snapshot.json"
                rejected = []
                if snapshot_path.exists():
                    snapshot = read_json(snapshot_path)
                    simulator.apply_snapshot(snapshot)
                else:
                    snapshot = None
                    for index in slot["indices"]:
                        candidate = point(simulator, shapes, pv_points, index)
                        simulator.restore_control_state(initial_controls)
                        simulator.dss.CtrlQueue.ClearQueue()
                        simulator.dss.Solution.DblHour(candidate["model_hour"])
                        try:
                            simulator.apply_snapshot(candidate)
                        except ValueError as error:
                            rejected.append({"profile_index": index, "error": str(error)})
                            continue
                        if simulator.baseline["status"] == "ok" and simulator.baseline["feasible"]:
                            snapshot = candidate
                            break
                        rejected.append({"profile_index": index, "baseline": simulator.baseline})
                    if snapshot is None:
                        write_json(finished, {"status": "excluded_baseline", "feeder_id": feeder["feeder_id"],
                                              "scenario": scenario, "slot": slot, "rejected": rejected,
                                              "note": "No feasible baseline among sampled alternatives; not an HC=0 label"})
                        continue
                    snapshot.update(baseline=simulator.baseline, rejected_candidates=rejected,
                                    engine_version=simulator.dss.Basic.Version(), source_manifest_hash=source_hash,
                                    scenario=scenario, season=slot["season"], slot=slot["slot"])
                    write_json(snapshot_path, snapshot)
                if snapshot["source_manifest_hash"] != source_hash:
                    raise ValueError("Snapshot source fingerprint changed")
                if simulator.baseline["status"] != "ok" or not simulator.baseline["feasible"]:
                    raise ValueError("Saved snapshot baseline is no longer feasible")
                graph_path = output / "graph.json"
                # Reuse the exact baseline features on resume: re-solving can
                # change float roundoff without changing the physical snapshot.
                graph = read_json(graph_path) if graph_path.exists() else extract_graph(simulator, snapshot)
                fingerprint = digest({"source": source_hash, "snapshot": snapshot, "graph": graph})
                write_json(output / "graph.json", graph)
                checkpoint_path = output / "labels.json"
                checkpoint = read_json(checkpoint_path) if checkpoint_path.exists() else {"fingerprint": fingerprint, "buses": {}}
                if checkpoint["fingerprint"] != fingerprint:
                    print(feeder["feeder_id"], scenario, slot["slot"], "stale label checkpoint discarded", flush=True)
                    checkpoint = {"fingerprint": fingerprint, "buses": {}}
                labels = checkpoint["buses"]
                buses = sample_buses(graph, config["buses_per_snapshot"], config["seed"] + snapshot["profile_index"])
                write_json(output / "sample_manifest.json", {"strategy": "depth-stratified, seeded per operating point",
                                                            "requested_buses": buses, "fingerprint": fingerprint})
                for bus in buses:
                    remaining()
                    if bus in labels:
                        continue
                    progress("labeling", scenario=scenario, slot=slot["slot"], processed=len(labels), requested=len(buses))
                    simulator.set_injection_bus(bus)
                    labels[bus] = find_capacity(simulator.evaluate, **{k: cfg[k] for k in (
                        "initial_kw", "ceiling_kw", "tolerance_kw", "audit_points")})
                    write_json(checkpoint_path, checkpoint)
                data = export_graph(graph, labels, output)
                valid = int(data.label_mask.sum())
                record = {"status": "no_valid_labels", "feeder_id": feeder["feeder_id"], "region": feeder["region"],
                          "environment": feeder["environment"], "scenario": scenario, "slot": slot["slot"],
                          "season": slot["season"], "hour": slot["hour"], "profile_index": snapshot["profile_index"],
                          "graph_path": str(output / "graph.pt"), "valid_labels": valid,
                          "candidate_buses": sum(node["is_load"] for node in graph["nodes"]),
                          "processed_buses": len(labels), "node_count": len(graph["nodes"]),
                          "existing_pv_kw": snapshot.get("existing_pv_kw", 0),
                          "existing_pv_dc_nameplate_kw": snapshot.get("existing_pv_dc_nameplate_kw", 0),
                          "label_statuses": dict(Counter(row["status"] for row in labels.values())),
                          "solve_count": sum(row["solve_count"] for row in labels.values()),
                          "search_seconds": sum(row["elapsed_seconds"] for row in labels.values()),
                          "fingerprint": fingerprint, "source_manifest_hash": source_hash,
                          "created_at": utc()}
                # A PV scenario with no installed PV can reproduce the base
                # operating point exactly. Do not inflate the dataset with it.
                static_files = {Path(key).name: value["sha256"] for key, value in source["files"].items()
                                if key.lower().endswith(".dss") and Path(key).name.lower() not in
                                ("master.dss", "loadshapes.dss", "loads.dss", "pvsystems.dss", "buscoords.dss")}
                record["operating_fingerprint"] = digest({"feeder_id": feeder["feeder_id"],
                    "profile_index": snapshot["profile_index"], "circuit": static_files,
                    "loads": snapshot["loads"], "controls": snapshot["control_state"],
                    "pvs": snapshot["pvs"], "source_voltage": next(n["kv_base_ln"] for n in graph["nodes"] if n["is_root"])})
                if valid >= config["minimum_valid_labels_per_snapshot"]:
                    progress("validation", scenario=scenario, slot=slot["slot"])
                    try:
                        if verifier is None:
                            verifier = Simulator(cfg)
                        verification = validate_sample(verifier, snapshot, labels, cfg, output / "graph.pt")
                        write_json(output / "validation.json", verification)
                        record.update(status="complete", graph_sha256=sha256(output / "graph.pt"))
                        accepted += 1
                    except Exception as error:
                        record.update(status="failed_validation", error=str(error))
                write_json(finished, record)
                print(feeder["feeder_id"], scenario, slot["slot"], record["status"], valid, flush=True)
            del simulator, verifier, shapes, pv_points
            gc.collect()
        except Exception as error:
            errors.append({"scenario": scenario, "error": str(error), "traceback": traceback.format_exc()})
            write_json(directory / "errors.json", errors)
            print(traceback.format_exc(), flush=True)
            # Deadline or low-disk errors stop this feeder; other errors only skip the scenario.
            if isinstance(error, TimeoutError) or "reserve" in str(error):
                break
    write_json(directory / "result.json", {"status": "complete" if not errors else "partial_or_failed",
                                           "new_samples": accepted, "errors": errors, "finished_at": utc()})
    if not errors and time.time() < deadline - 20:
        progress("compact_replay_sources")
        try:
            from .compact import compact_feeder
            compact_feeder(config, feeder)
        except Exception as error:
            write_json(directory / "compaction_error.json", {"error": str(error), "traceback": traceback.format_exc()})
            print(traceback.format_exc(), flush=True)
    progress("finished")


def publish(root, state):
    """Rebuild the dataset manifest, splits and summary from completed samples.

    Duplicate operating points (e.g. a PV scenario whose feeder has no PV, so
    it equals the base case) are dropped. Splits are made per region at the
    feeder level, so all snapshots and scenarios of a feeder share a split.
    Also writes ``training_config.json`` (configs/sweepgnn.json pointed at the
    published graphs).

    Args:
        root: Run output directory.
        state: Supervisor run state (config, status, timestamps).

    Returns:
        The summary dict written to ``summary.json``.
    """
    from ..pipeline import split_feeders
    records, excluded, seen = [], Counter(), set()
    for path in sorted((root / "samples").glob("*/*/*/sample.json")):
        record = read_json(path)
        if record["status"] == "complete":
            key = record.get("operating_fingerprint", record["fingerprint"])
            if key in seen:
                excluded["duplicate_operating_point"] += 1
            else:
                seen.add(key)
                records.append(record)
        else:
            excluded[record["status"]] += 1
    splits = {"train": [], "val": [], "test": []}
    for region in state["config"]["regions"]:
        region_split = split_feeders([r["feeder_id"] for r in records if r["region"] == region], state["config"]["seed"])
        for key in splits:
            splits[key].extend(region_split[key])
    write_json(root / "splits.json", splits)
    assignment = {f: key for key, fs in splits.items() for f in fs}
    counts = {key: {"graphs": sum(assignment[r["feeder_id"]] == key for r in records),
                    "feeders": len(fs), "labels": sum(r["valid_labels"] for r in records if assignment[r["feeder_id"]] == key)}
              for key, fs in splits.items()}
    summary = {"updated_at": utc(), "run_status": state["status"], "started_at": state["started_at"],
               "deadline_at": state["deadline_at"], "graphs": len(records),
               "physical_feeders": len(assignment), "valid_labels": sum(r["valid_labels"] for r in records),
               "regions": dict(Counter(r["region"] for r in records)),
               "physical_feeders_by_region": {region: len({r["feeder_id"] for r in records if r["region"] == region}) for region in state["config"]["regions"]},
               "scenarios": dict(Counter(r["scenario"] for r in records)),
               "seasons": dict(Counter(r["season"] for r in records)),
               "hours": dict(Counter(r["hour"] for r in records)),
               "graphs_with_positive_existing_pv": sum(r["existing_pv_kw"] > 1e-6 for r in records),
               "split_counts": counts, "excluded_samples": dict(excluded),
               "disk_free_bytes": shutil.disk_usage(root).free,
               "train_val_test_available": all(counts[k]["labels"] > 0 for k in counts),
               "notes": ["Each graph is one physical feeder at one operating point/scenario; graphs are correlated.",
                         "All times/scenarios of a feeder stay in one split. No training has been run.",
                         "Only baseline-feasible, tree-compatible, successfully validated samples are included.",
                         "Deadline/cost ordering favors smaller feeders. Coverage is not population-representative.",
                         "Snapshot AC hosting capacity is not annual, weather-certified DC PV hosting capacity.",
                         "Splits can change while new feeders arrive; train from a stopped/frozen run."]}
    write_json(root / "dataset_manifest.json", {"summary": summary, "samples": records})
    write_json(root / "summary.json", summary)
    training = read_json(Path(__file__).resolve().parents[3] / "configs" / "sweepgnn.json")
    training.update(graphs=[r["graph_path"] for r in records], split_file=str(root / "splits.json"), output_dir=str(root / "training"))
    write_json(root / "training_config.json", training)
    return summary


def supervise(config_path, hours=None):
    """Run the corpus until the queue empties, the deadline passes, or a stop signal.

    Args:
        config_path: Corpus settings JSON.
        hours: On resume, reset the deadline to now + ``hours``.
    """
    config = settings(config_path)
    root = Path(config["output_dir"])
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / "run.lock"
    # Advisory flock prevents duplicate supervisors and releases after a crash.
    import fcntl
    lock = lock_path.open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock.seek(0)
    lock.truncate()
    lock.write(str(os.getpid()))
    lock.flush()
    state_path = root / "run_state.json"
    ident = identity(config)
    if state_path.exists():
        state = read_json(state_path)
        if state["identity"] != ident:
            # Settings changes are still rejected by create_plan's settings hash.
            print(utc(), "run identity updated (code fingerprinting removed)", flush=True)
            state["identity"] = ident
    else:
        state = {"identity": ident, "config": config, "started_at": config["started_at"],
                 "deadline_at": config["deadline_at"], "jobs": {}}
    if hours is not None:
        if hours <= 0:
            raise ValueError("--hours must be positive")
        state["deadline_at"] = datetime.fromtimestamp(time.time() + hours * 3600, timezone.utc).isoformat()
    for feeder_id, job in state["jobs"].items():
        saved_result = root / "jobs" / feeder_id / "result.json"
        if saved_result.exists() and read_json(saved_result)["status"] == "complete":
            job["status"] = "complete"
        if job["status"] in ("running", "timeout", "failed", "partial_or_failed"):
            job["status"] = "interrupted"
    deadline = datetime.fromisoformat(state["deadline_at"]).timestamp()
    state.update(status="running", pid=os.getpid(), last_resumed_at=utc())
    write_json(state_path, state)
    seed_cache(root)
    plan = queue_order(create_plan(config), root)
    if os.environ.get("SOLAR_HC_MIN_FREE_GIB"):
        # Operational override (not part of the plan hash) for a nearly full disk.
        config["minimum_free_bytes"] = int(float(os.environ["SOLAR_HC_MIN_FREE_GIB"]) * 1024**3)
        print(utc(), "minimum_free_bytes override", config["minimum_free_bytes"], flush=True)
    write_json(root / "queue.json", plan)
    stop_requested = False

    def stop(_signum, _frame):
        """Signal handler: request a graceful stop after the current loop."""
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    active = {}
    prefetchers = []
    if config.get("prefetch_lookahead", 3) > 0:
        for region in config["regions"]:
            plog = (root / "prefetch" / f"{region}.log")
            plog.parent.mkdir(parents=True, exist_ok=True)
            handle = plog.open("a", buffering=1)
            prefetchers.append((subprocess.Popen([sys.executable, "-m", "solar_hc.corpus.prefetch", "--run-config",
                                                  str(Path(config_path).resolve()), "--region", region],
                                                 stdout=handle, stderr=subprocess.STDOUT), handle))
            print(utc(), "prefetcher started", region, flush=True)
    awake = None
    if sys.platform == "darwin":
        awake = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    last_publish = 0
    try:
        while True:
            now = time.time()
            disk_low = shutil.disk_usage(root).free < config["minimum_free_bytes"]
            should_stop = stop_requested or now >= deadline - config["finalization_seconds"]
            for region, entry in list(active.items()):
                process, feeder_id, started, log = entry
                if should_stop or now - started >= config["worker_timeout_seconds"]:
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                    state["jobs"][feeder_id]["status"] = "interrupted" if should_stop else "timeout"
                if process.poll() is not None:
                    result = root / "jobs" / feeder_id / "result.json"
                    if state["jobs"][feeder_id]["status"] == "running":
                        state["jobs"][feeder_id]["status"] = read_json(result)["status"] if result.exists() else "failed"
                    state["jobs"][feeder_id].update(exit_code=process.returncode, ended_at=utc())
                    log.close()
                    del active[region]
            if should_stop:
                state["status"] = "stopped" if stop_requested else "deadline_reached"
                break
            if not disk_low:
                for region in config["regions"]:
                    if region in active:
                        continue
                    candidates = [f for f in plan["regions"][region] if state["jobs"].get(f["feeder_id"], {}).get("status") not in
                                  ("complete", "partial_or_failed", "timeout", "failed", "running")]
                    if not candidates:
                        continue
                    feeder = candidates[0]
                    feeder_id = feeder["feeder_id"]
                    directory = root / "jobs" / feeder_id
                    directory.mkdir(parents=True, exist_ok=True)
                    worker_deadline = min(deadline - config["finalization_seconds"], now + config["worker_timeout_seconds"] - 10)
                    write_json(directory / "job.json", {"config": config, "feeder": feeder, "identity": ident,
                                                        "supervisor_pid": os.getpid(),
                                                        "deadline_epoch": worker_deadline})
                    (directory / "result.json").unlink(missing_ok=True)
                    log = (directory / "worker.log").open("a", buffering=1)
                    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
                    process = subprocess.Popen([sys.executable, "-m", "solar_hc.corpus.run", "--worker", str(directory / "job.json")],
                                               stdout=log, stderr=subprocess.STDOUT, env=env)
                    active[region] = process, feeder_id, now, log
                    state["jobs"][feeder_id] = {"status": "running", "pid": process.pid, "region": region, "started_at": utc()}
                    print(utc(), "started", feeder_id, flush=True)
            if now - last_publish >= 30:
                write_json(state_path, state)
                summary = publish(root, state)
                print(utc(), "progress", summary["physical_feeders"], "feeders", summary["graphs"], "graphs", summary["valid_labels"], "labels", flush=True)
                last_publish = now
            if not active:
                if disk_low:
                    # Free space on macOS swings by GBs (system indexers release
                    # temporary space); wait for it instead of ending the run.
                    if now - last_publish >= 30:
                        print(utc(), "disk below reserve; waiting for free space", flush=True)
                        write_json(state_path, state)
                        last_publish = now
                    time.sleep(30)
                    continue
                state["status"] = "queue_finished"
                break
            time.sleep(2)
    except BaseException:
        state["status"] = "failed"
        raise
    finally:
        for process, _, _, log in active.values():
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            log.close()
        for process, handle in prefetchers:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
            handle.close()
        if awake is not None:
            awake.terminate()
        state["updated_at"] = utc()
        write_json(state_path, state)
        publish(root, state)
        lock.close()
    print(utc(), state["status"], flush=True)


def main():
    """CLI entry point: supervisor (default), ``--worker`` or ``--status``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/corpus_10h.json")
    parser.add_argument("--hours", type=float, help="On resume, give the run this many additional wall-clock hours")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.worker:
        produce(args.worker)
    elif args.status:
        import json
        root = Path(settings(args.config)["output_dir"])
        print(json.dumps(read_json(root / "summary.json"), indent=2))
    else:
        supervise(args.config, args.hours)


if __name__ == "__main__":
    main()
