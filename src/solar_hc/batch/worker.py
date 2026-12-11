"""One isolated feeder process, with durable stage progress and bounded labels.

Spawned by ``solar_hc.batch.runner`` as
``python -m solar_hc.batch.worker <job.json> --attempt-id <id>``. It runs the
per-feeder pipeline in stages (topology download and tree check, profile
download, snapshot selection and graph extraction, hosting-capacity labeling of
a depth-stratified bus sample, independent validation), writing
``progress.json`` at each stage boundary and ``result.json`` at the end. Running
in a separate process isolates the native OpenDSS engine and lets the driver
enforce a timeout and measure peak memory per feeder.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stdout, redirect_stderr
import gc
import hashlib
from pathlib import Path
import resource
import sys
import time
import traceback

from ..common import paths, read_json, write_json


def sample_buses(graph, count, seed):
    """Choose a depth-stratified, seeded sample of customer (load) buses.

    Load buses are sorted by tree depth (hops from the substation), with a
    seeded hash breaking ties, and ``count`` of them are taken at evenly
    spaced positions so shallow and deep customers are both represented.

    Args:
        graph: Graph dict from ``graph.extract_graph`` (uses ``nodes`` with
            ``is_load``, ``depth`` and ``name``).
        count: Number of buses to return; None (or >= the number of load
            buses) returns all of them.
        seed: Integer seed for the tie-break hash.

    Returns:
        List of bus names.
    """
    nodes = [node for node in graph["nodes"] if node["is_load"]]
    nodes.sort(key=lambda node: (node["depth"], hashlib.sha256(f'{seed}:{node["name"]}'.encode()).hexdigest()))
    if count is None or count >= len(nodes):
        return [node["name"] for node in nodes]
    indices = [round(i * (len(nodes) - 1) / (count - 1)) for i in range(count)] if count > 1 else [len(nodes) // 2]
    return [nodes[index]["name"] for index in indices]


def execute(job, directory, attempt_id):
    """Run every stage for one (feeder, scenario) job and write result.json.

    Failures are caught and classified by the stage that raised them
    (``excluded_topology`` if the feeder is not a tree, ``excluded_baseline``
    if no feasible baseline snapshot was found, ``failed_validation``, or
    ``failed``); the traceback goes to traceback.txt.

    Args:
        job: Parsed job.json (``curation_config``, ``max_buses``,
            ``validation_buses``, ``seed``, ``metadata``).
        directory: Job directory receiving progress/result files.
        attempt_id: Driver-assigned id echoed into every output so stale
            files from earlier attempts are not mistaken for this one.

    Returns:
        The result dict (status, per-stage timings in seconds, label summary,
        peak RSS in bytes, ...).
    """
    # Imports count toward worker wall time, but not the individual stage timers.
    from ..graph import extract_graph
    from ..pipeline import label, prepare
    from ..simulator import Simulator
    from ..source import download
    from ..validation import validate

    config = job["curation_config"]
    stage = "initializing"
    timings = {}
    result = {"job_id": job["job_id"], "attempt_id": attempt_id,
              "metadata": job["metadata"], "usable": False}

    @contextmanager
    def measured(name):
        """Context manager: mark ``name`` as the current stage and time it."""
        nonlocal stage
        stage = name
        write_json(directory / "progress.json", {"stage": stage, "attempt_id": attempt_id, "timings_seconds": timings})
        start = time.perf_counter()
        try:
            yield
        finally:
            timings[name] = time.perf_counter() - start
            write_json(directory / "progress.json", {"stage": stage, "attempt_id": attempt_id, "timings_seconds": timings})

    try:
        with measured("topology_download"):
            download(config, include_profiles=False)
        with measured("topology_check"):
            simulator = Simulator(config, topology_only=True)
            topology = extract_graph(simulator, {"loads": []})
            result["topology"] = topology["topology"]
            del simulator, topology
            gc.collect()
        with measured("profile_download"):
            download(config)
        with measured("snapshot_and_graph"):
            prepared = prepare(config)
            graph = prepared[2]
            chosen = sample_buses(graph, job["max_buses"], job["seed"])
            if not chosen:
                raise ValueError("Feeder has no customer buses eligible for labels")
            result["requested_buses"] = chosen
            result["topology"] = graph["topology"]
            _, output = paths(config)
            write_json(output / "sample_manifest.json", {
                "strategy": "depth_stratified_v1", "seed": job["seed"],
                "requested_buses": chosen, "run_fingerprint": prepared[3],
                "note": "Only these buses are requested in this benchmark; other customer buses remain unlabeled."})
        with measured("label_and_export"):
            result["summary"] = label(config, prepared=prepared, candidate_buses=chosen)
            result["graph_path"] = str(output / "graph.pt")
            result["snapshot_id"] = prepared[3]
            result["source_manifest"] = str(paths(config)[0] / "manifest.json")
            prepared = None
            gc.collect()
        if result["summary"]["valid_labels"] == 0:
            result["status"] = "no_valid_labels"
        else:
            with measured("independent_validation"):
                result["validation"] = validate(config, max_buses=job["validation_buses"])
            result["usable"] = True
            result["status"] = "complete" if result["summary"]["pending_buses"] == 0 else "sample_complete"
    except Exception as error:
        raw, output = paths(config)
        result["status"] = ("excluded_topology" if stage == "topology_check" else
                            "excluded_baseline" if stage == "snapshot_and_graph" and (output / "baseline_audit.json").exists() else
                            "failed_validation" if stage == "independent_validation" else "failed")
        result["failed_stage"] = stage
        result["error"] = {"type": type(error).__name__, "message": str(error)}
        if (output / "baseline_audit.json").exists():
            audit = read_json(output / "baseline_audit.json")
            result["baseline_audit_status"] = audit["status"]
            result["snapshot_attempts"] = len(audit.get("rejected", []))
        (directory / "traceback.txt").write_text(traceback.format_exc())
    result["timings_seconds"] = timings
    # ru_maxrss is bytes on macOS but kilobytes on Linux.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["peak_rss_bytes"] = int(peak if sys.platform == "darwin" else peak * 1024)
    write_json(directory / "result.json", result)
    return result


def main():
    """Parse CLI arguments and run one job, logging to worker.log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--attempt-id", required=True)
    args = parser.parse_args()
    directory = args.job.resolve().parent
    with (directory / "worker.log").open("a", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        execute(read_json(args.job), directory, args.attempt_id)


if __name__ == "__main__":
    main()
