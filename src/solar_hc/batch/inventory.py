from __future__ import annotations

import csv
import hashlib
import io
import math
from pathlib import Path
import re
import urllib.request

from ..common import read_json, sha256, write_json

BUCKET = "https://oedi-data-lake.s3.amazonaws.com/"


def number(value, default=None):
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def load_metrics(region, directory):
    key = f"SMART-DS/v1.0/2016/{region}/full_dataset_analysis/base_timeseries/metrics.csv"
    path = Path(directory) / f"{region.lower()}-2016-metrics.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(BUCKET + key, timeout=60) as response:
            body = response.read()
        path.write_bytes(body)
    rows = [row for row in csv.DictReader(io.StringIO(path.read_text())) if "--" in row["Feeder Name"]]
    return rows, {"url": BUCKET + key, "sha256": sha256(path), "feeder_rows": len(rows)}


def source_location(region, feeder, known_paths):
    matches = [path for path in known_paths if f"/{region}/" in path and path.rstrip("/").split("/")[-1] == feeder]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous source location: {region}/{feeder}")
    if matches:
        prefix, relative = matches[0].split("scenarios/", 1)
        return prefix, "scenarios/" + relative.rstrip("/") + "/Master.dss"
    # The release names SFO/AUS partitions P<number>U/R and GSO partitions
    # industrial/rural/urban-suburban. The subsequent download verifies the key.
    if region in ("SFO", "AUS"):
        match = re.match(r"(p\d+[ur])hs", feeder, re.I)
        if not match:
            raise ValueError(f"Cannot resolve partition for {region}/{feeder}")
        partition = match[1].upper()
    else:
        partition = {"i": "industrial", "r": "rural", "u": "urban-suburban"}.get(feeder[0].lower())
        if not partition:
            raise ValueError(f"Cannot resolve GSO partition for {feeder}")
    prefix = f"SMART-DS/v1.0/2016/{region}/{partition}/"
    return prefix, f"scenarios/base_timeseries/opendss/{feeder.split('--')[0]}/{feeder}/Master.dss"


def choose_feeders(settings):
    directory = Path(settings["inventory_dir"])
    inventory_path = directory / "smartds-2016-feeders.json"
    known = read_json(inventory_path)["feeders"] if inventory_path.exists() else []
    tables, sources, selected = {}, {}, []
    used = set(settings.get("exclude_feeder_ids", []))
    for stratum in settings["strata"]:
        region = stratum["region"]
        if region not in tables:
            tables[region], sources[region] = load_metrics(region, directory)
        candidates = []
        for row in tables[region]:
            customers = number(row["Total Number of Customers"])
            if customers is None or not stratum["min_customers"] <= customers <= stratum["max_customers"]:
                continue
            prefix, master = source_location(region, row["Feeder Name"], known)
            partition = prefix.rstrip("/").split("/")[-1]
            environment = ("industrial" if partition == "industrial" else
                           "rural" if number(row.get("Percentage of Rural Customers"), 0) >= 50 else "urban")
            if environment != stratum["environment"]:
                continue
            # This benchmark targets the tree pipeline, so prefer explicitly
            # loop-free source models. Extraction still checks actual topology.
            if number(row.get("Number of Closed Loops"), 0) != 0:
                continue
            feeder_id = f"{region}_{partition}_{row['Feeder Name']}"
            if feeder_id in used:
                continue
            tie = hashlib.sha256(f"{settings['seed']}:{feeder_id}".encode()).hexdigest()
            metadata = {"stratum": stratum["name"], "region": region, "partition": partition,
                        "environment": environment, "size_group": stratum["size"],
                        "source_customers": int(customers), "source_closed_loops": 0,
                        "source_voltage_kv": number(row.get("Nominal Voltage of Source (kV)")),
                        "feeder_id": feeder_id, "source_prefix": prefix, "base_master_key": master}
            candidates.append((abs(customers - stratum["target_customers"]), tie, metadata))
        if not candidates:
            raise ValueError(f"No eligible feeder for stratum {stratum['name']}")
        chosen = min(candidates, key=lambda item: item[:2])[2]
        selected.append(chosen)
        used.add(chosen["feeder_id"])
    return {"scope": "SMART-DS v1.0 2016", "selection": "closest customer-count target per declared stratum; loop-free metadata; seeded tie-break",
            "metrics_sources": sources, "feeders": selected}
