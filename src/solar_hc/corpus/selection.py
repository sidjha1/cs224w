"""Choose candidate SMART-DS feeders for the training corpus and build per-feeder configs.

``create_plan`` filters each region's metrics table to loop-free feeders in a
customer-count window, groups them into (environment, size) strata, and
interleaves the strata round-robin (smallest feeders first) into a per-region
candidate queue saved as ``plan.json``. ``feeder_config`` turns a planned
feeder plus a PV scenario into the per-feeder config that the download,
simulation and labeling code consumes.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from ..batch.inventory import load_metrics, number, source_location
from ..common import digest, load_config, read_json, write_json


def settings(path="configs/training_corpus.json"):
    """Load corpus settings, resolving directory entries relative to the file.

    Args:
        path: Corpus settings JSON.

    Returns:
        Settings dict with absolute ``output_dir``, ``inventory_dir`` and
        ``template_config``.
    """
    path = Path(path).resolve()
    value = read_json(path)
    for key in ("output_dir", "inventory_dir", "template_config"):
        value[key] = str((path.parent / value[key]).resolve())
    return value


def create_plan(config):
    """Create (or reload) the per-region candidate-feeder plan.

    Args:
        config: Corpus settings (``regions``, ``minimum_customers``,
            ``maximum_customers``, ``candidate_feeders_per_region``,
            ``feeders_per_region``, ``seed``, ...).

    Returns:
        Plan dict with ``settings_hash``, metrics provenance and
        ``regions: {region: [feeder records in queue order]}``.

    Raises:
        ValueError: If the saved plan was made with different settings, or a
            region has fewer candidates than ``feeders_per_region``.
    """
    root = Path(config["output_dir"])
    path = root / "plan.json"
    identity = digest(config)
    if path.exists():
        plan = read_json(path)
        if plan["settings_hash"] != identity:
            raise ValueError("Corpus settings changed; choose a fresh output_dir")
        return plan
    inventory = Path(config["inventory_dir"]) / "smartds-2016-feeders.json"
    known = read_json(inventory)["feeders"] if inventory.exists() else []
    regions, sources = {}, {}
    for region in config["regions"]:
        rows, sources[region] = load_metrics(region, config["inventory_dir"])
        candidates = []
        for row in rows:
            count = number(row["Total Number of Customers"])
            if count is None or not config["minimum_customers"] <= count <= config["maximum_customers"]:
                continue
            if number(row.get("Number of Closed Loops"), 0) != 0:
                continue
            prefix, master = source_location(region, row["Feeder Name"], known)
            partition = prefix.rstrip("/").split("/")[-1]
            environment = ("industrial" if partition == "industrial" else
                           "rural" if partition == "rural" or partition.endswith("R") or number(row.get("Percentage of Rural Customers"), 0) >= 50 else "urban")
            feeder = {"feeder_id": f"{region}_{partition}_{row['Feeder Name']}", "region": region,
                      "partition": partition, "environment": environment, "source_customers": int(count),
                      "source_prefix": prefix, "master_key": master}
            feeder["tie"] = hashlib.sha256(f"{config['seed']}:{feeder['feeder_id']}".encode()).hexdigest()
            feeder["size"] = "small" if count <= 50 else "medium" if count <= 150 else "larger"
            candidates.append(feeder)
        # Round-robin environment/size strata; smaller systems first within each
        # stratum keep this initial corpus practical while retaining real feeders.
        buckets = {}
        for feeder in candidates:
            buckets.setdefault((feeder["environment"], feeder["size"]), []).append(feeder)
        for bucket in buckets.values():
            bucket.sort(key=lambda item: (item["source_customers"], item["tie"]))
        selected = []
        while buckets and len(selected) < config["candidate_feeders_per_region"]:
            for key in sorted(list(buckets), key=lambda pair: ({"small": 0, "medium": 1, "larger": 2}[pair[1]], pair[0])):
                selected.append(buckets[key].pop(0))
                if not buckets[key]:
                    del buckets[key]
                if len(selected) == config["candidate_feeders_per_region"]:
                    break
        if len(selected) < config["feeders_per_region"]:
            raise ValueError(f"Insufficient candidate feeders for {region}: {len(selected)}")
        regions[region] = selected
    plan = {"settings_hash": identity, "config": config, "metrics_sources": sources, "regions": regions}
    write_json(path, plan)
    return plan


def feeder_config(config, feeder, scenario):
    """Build the per-feeder pipeline config for one SMART-DS scenario.

    Args:
        config: Corpus settings.
        feeder: Feeder record from ``create_plan``.
        scenario: SMART-DS scenario directory, e.g. ``"base_timeseries"`` or
            ``"solar_high_batteries_none_timeseries"``.

    Returns:
        The template config overlaid with this feeder's S3 location, local
        data/cache directories, download settings and a 20000 kW search
        ceiling.
    """
    template = load_config(config["template_config"])
    return {**template, "source_prefix": feeder["source_prefix"],
            "master_key": feeder["master_key"].replace("scenarios/base_timeseries/", f"scenarios/{scenario}/", 1),
            "feeder_id": feeder["feeder_id"],
            "data_dir": str(Path(config["output_dir"]) / "sources" / scenario),
            "shared_cache_dir": str(Path(config["output_dir"]).parent / "smartds_source_cache"),
            "reuse_http_connections": True, "download_workers": config["download_workers"], "ceiling_kw": 20000.0}
