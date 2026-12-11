"""Independent boundary re-solves using a fresh engine for each labeled bus.

A label ``hc_kw`` is a bracket ``[lower, upper]`` found by ``search``. This
check rebuilds the OpenDSS circuit from scratch for each (sampled) bus and
confirms that ``lower`` kW is feasible and ``upper`` kW violates a limit, so
the label does not depend on solver state left over from the search. It also
checks that ``graph.pt`` agrees with ``labels.json``. Run via
``python -m solar_hc.cli validate``.
"""
from __future__ import annotations

import torch

from .common import paths, read_json, write_json
from .pipeline import prepare
from .simulator import Simulator


def validate(config, max_buses=None):
    """Re-verify the label checkpoint and exported graph for one feeder.

    Args:
        config: feeder config from ``common.load_config``.
        max_buses: if set, re-solve only this many labeled buses, spread
            evenly over the sorted HC values; ``None`` checks all of them.

    Returns:
        Summary dict (counts, whether sampled, method); the full per-bus
        results are also written to ``processed/<feeder>/validation.json``.

    Raises:
        ValueError: on any fingerprint, tensor, bracket or re-solve mismatch.
    """
    if max_buses is not None and (not isinstance(max_buses, int) or max_buses < 1):
        raise ValueError("max_buses must be a positive integer or None")
    _, snapshot, graph, fingerprint = prepare(config)
    _, output = paths(config)
    checkpoint = read_json(output / "labels.json")
    if checkpoint["fingerprint"] != fingerprint:
        raise ValueError("Label checkpoint mismatch")
    tensor = torch.load(output / "graph.pt", weights_only=True)
    ids = {node["name"]: i for i, node in enumerate(graph["nodes"])}
    expected_mask = torch.zeros(len(ids), dtype=torch.bool)
    checks = {}
    valid = [(bus, record) for bus, record in checkpoint["buses"].items() if record["status"] == "ok"]
    valid.sort(key=lambda pair: (pair[1]["hc_kw"], pair[0]))
    for bus, record in valid:
        expected_mask[ids[bus]] = True
        if abs(tensor["y"][ids[bus]].item() - record["hc_kw"]) > 1e-4:
            raise ValueError(f"Exported target mismatch for {bus}")
    selected = valid
    if max_buses is not None and len(valid) > max_buses:
        # Evenly spaced picks over the HC-sorted list cover small and large labels.
        indices = [round(i * (len(valid) - 1) / (max_buses - 1)) for i in range(max_buses)] if max_buses > 1 else [len(valid) // 2]
        selected = [valid[i] for i in indices]
    for bus, record in selected:
        if not 0 <= record["hc_kw"] < record["upper_bound_kw"] <= config["ceiling_kw"]:
            raise ValueError(f"Invalid capacity bracket at {bus}")
        if record["upper_bound_kw"] - record["hc_kw"] > config["tolerance_kw"]:
            raise ValueError(f"Capacity bracket too wide at {bus}")
        simulator = Simulator(config)
        simulator.apply_snapshot(snapshot)
        if not simulator.baseline["feasible"]:
            raise ValueError(f"Fresh baseline infeasible for {bus}")
        simulator.set_injection_bus(bus)
        low = simulator.evaluate(record["hc_kw"])
        high = simulator.evaluate(record["upper_bound_kw"])
        if low["status"] != "ok" or not low["feasible"] or high["status"] != "ok" or high["feasible"]:
            raise ValueError(f"Independent boundary validation failed for {bus}")
        checks[bus] = {"lower_kw": record["hc_kw"], "upper_kw": record["upper_bound_kw"],
                       "at_lower": low, "at_upper": high}
    if not torch.equal(tensor["label_mask"], expected_mask):
        raise ValueError("Exported label mask mismatch")
    result = {"status": "ok", "validated_buses": len(checks),
              "total_valid_labels": len(valid), "sampled": len(selected) < len(valid),
              "pending_buses": sum(node["is_load"] for node in graph["nodes"]) - len(checkpoint["buses"]),
              "method": "fresh engine per bus; independent feasible-lower and physically infeasible-upper solves",
              "fingerprint": fingerprint, "checks": checks}
    write_json(output / "validation.json", result)
    return {key: value for key, value in result.items() if key not in ("checks", "fingerprint")}
