"""Coincident seasonal snapshots, with original source time indices preserved.

A "snapshot" is one operating point of a feeder: every load's P/Q and every
existing PV system's output at a single 15-minute step of the SMART-DS annual
profiles (35040 steps, index 0 = the interval ending 00:15 on day 1). The
corpus labels hosting capacity at a few seasonal daytime snapshots per feeder.
"""
from copy import deepcopy
import hashlib
import random

import numpy as np


def schedule(config, feeder_id):
    """List the snapshot slots (season x hour) and candidate profile indices for a feeder.

    For each season centre day in ``config["season_days"]`` it draws
    ``snapshot_alternatives`` distinct days within +/-20 days, and for each
    hour in ``config["hours"]`` gives the profile index of that hour on each
    drawn day. The caller uses the first alternative whose baseline is
    feasible. The RNG is seeded by (seed, feeder_id), so every PV scenario of a
    physical feeder gets identical operating points.

    Args:
        config: Corpus settings (``seed``, ``season_days``, ``hours``,
            ``snapshot_alternatives``).
        feeder_id: Feeder identifier.

    Returns:
        List of dicts with ``slot`` name, ``season`` (1-based), ``hour`` and
        candidate ``indices`` into the 15-minute annual profile.
    """
    seed = int(hashlib.sha256(f'{config["seed"]}:{feeder_id}'.encode()).hexdigest()[:16], 16)
    rng = random.Random(seed)
    items = []
    for season, center in enumerate(config["season_days"], 1):
        days = rng.sample(range(max(1, center - 20), min(365, center + 20) + 1), config["snapshot_alternatives"])
        for hour in config["hours"]:
            items.append({"slot": f"season{season}_hour{hour:g}", "season": season,
                          # 96 steps per day; index k covers the interval ending at (k+1)/4 h.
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
    """Build the snapshot dict for one profile index.

    Args:
        simulator: ``Simulator`` whose ``loads`` give base kW/kvar and shapes.
        shapes: Output of ``capture_profiles``: per-shape {index: (p_mult, q_mult)}.
        pv_points: Existing-PV state per index from ``capture_profiles``.
        index: 15-minute profile index.

    Returns:
        Snapshot dict with per-load ``kw``/``kvar``, existing PV state, model
        day/hour and the aggregate load in kW, ready for
        ``Simulator.apply_snapshot``.
    """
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
