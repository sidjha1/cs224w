"""Coincident seasonal snapshots, with original source time indices preserved."""
from copy import deepcopy
import hashlib
import random

import numpy as np


def schedule(config, feeder_id):
    # Identical operating points across PV scenarios of a physical feeder.
    seed = int(hashlib.sha256(f'{config["seed"]}:{feeder_id}'.encode()).hexdigest()[:16], 16)
    rng = random.Random(seed)
    items = []
    for season, center in enumerate(config["season_days"], 1):
        days = rng.sample(range(max(1, center - 20), min(365, center + 20) + 1), config["snapshot_alternatives"])
        for hour in config["hours"]:
            items.append({"slot": f"season{season}_hour{hour:g}", "season": season,
                          "hour": hour, "indices": [(day - 1) * 96 + round(hour * 4) - 1 for day in days]})
    return items


def capture_profiles(simulator, indices):
    """Read each annual shape once; retain only requested points in Python."""
    shapes, npts = {}, None
    for record in simulator.loads:
        name = record["shape"]
        if name in shapes:
            continue
        simulator.dss.LoadShape.Name(name)
        if simulator.dss.LoadShape.UseActual() or abs(simulator.dss.LoadShape.SInterval() - 900) > 1e-6:
            raise ValueError(f"Expected normalized 15-minute load shape: {name}")
        p = np.asarray(simulator.dss.LoadShape.PMult(), dtype=float)
        q = np.asarray(simulator.dss.LoadShape.QMult(), dtype=float)
        if q.size == 0 or (q.size == 1 and q[0] == 0 and p.size > 1):
            q = p
        if len(p) != len(q) or (npts is not None and npts != len(p)):
            raise ValueError("Load profiles have inconsistent time axes")
        if not np.isfinite(p).all() or not np.isfinite(q).all() or max(indices) >= len(p):
            raise ValueError("Invalid or incomplete annual profile")
        npts = len(p)
        shapes[name] = {index: (float(p[index]), float(q[index])) for index in indices}
    if npts is None:
        raise ValueError("No enabled loads")
    return shapes, {index: simulator.pv.at(index, npts) for index in indices}


def point(simulator, shapes, pv_points, index):
    loads = []
    for record in simulator.loads:
        p, q = shapes[record["shape"]][index]
        loads.append({**record, "kw": record["base_kw"] * p, "kvar": record["base_kvar"] * q})
    return {"profile_index": index, "model_day": index // 96 + 1,
            "model_hour": (index + 1) * .25, "hour_of_day": ((index + 1) * .25) % 24,
            "aggregate_load_kw": sum(record["kw"] for record in loads),
            "loads": loads, "pvs": deepcopy(pv_points[index]),
            "selection": "seeded seasonal/daytime points; first baseline-feasible alternative per slot",
            "solar_assumption": "additional PV is tested AC kW at unity power factor",
            "rejected_lower_load_snapshots": []}
