"""Bracket the first physical violation; never turn numerical failures into HC labels.

Hosting capacity at one bus is found by (1) doubling the injected kW from
``initial_kw`` until a voltage/thermal violation appears or ``ceiling_kw`` is
reached, (2) auditing evenly spaced points on ``[0, upper]`` to catch
non-monotonic feasibility, then (3) bisecting the feasible/infeasible boundary
to within ``tolerance_kw``. The reported ``hc_kw`` is the feasible lower end
of the final bracket (a conservative label).
"""
from __future__ import annotations

import time

import numpy as np


def find_capacity(evaluate, *, initial_kw, ceiling_kw, tolerance_kw, audit_points):
    """Search for the largest feasible added PV size at one bus.

    Args:
        evaluate: callable ``kw -> {"status": str, "feasible": bool, ...}``
            that solves the circuit with ``kw`` of new PV at the bus.
            ``status != "ok"`` means a numerical failure (not a violation).
        initial_kw: first trial size of the doubling phase, kW.
        ceiling_kw: largest size ever tried, kW.
        tolerance_kw: stop bisecting when ``upper - lower <= tolerance_kw``.
        audit_points: number of evenly spaced audit solves on ``[0, upper]``.

    Returns:
        Dict with ``status`` (``ok``, ``ceiling_reached``, ``baseline_violation``,
        ``nonmonotonic`` or a solver failure status), ``hc_kw`` (only when ok),
        the bracket bounds in kW, solve count, wall time, and every trial.
    """
    started = time.perf_counter()
    trials = {}

    def trial(kw):
        """Evaluate ``kw`` once and memoize the result."""
        kw = float(kw)
        if kw not in trials:
            trials[kw] = evaluate(kw)
        return trials[kw]

    def finish(status, lower=None, upper=None):
        """Package the outcome and the full trial log."""
        return {"status": status, "hc_kw": lower if status == "ok" else None,
                "lower_bound_kw": lower, "upper_bound_kw": upper,
                "solve_count": len(trials), "elapsed_seconds": time.perf_counter() - started,
                "trials": [{"kw": kw, **result} for kw, result in sorted(trials.items())]}

    baseline = trial(0)
    if baseline["status"] != "ok":
        return finish(baseline["status"])
    if not baseline["feasible"]:
        return finish("baseline_violation")
    lower, upper = 0.0, float(initial_kw)
    while True:
        result = trial(upper)
        if result["status"] != "ok":
            return finish(result["status"], lower)
        if not result["feasible"]:
            break
        lower = upper
        if upper >= ceiling_kw:
            return finish("ceiling_reached", lower)
        upper = min(upper * 2, ceiling_kw)
    # Audit the entire discovered interval. This detects sampled nonmonotonicity;
    # it is not a mathematical proof of monotonicity or a search beyond this bracket.
    for kw in np.linspace(0, upper, audit_points):
        result = trial(kw)
        if result["status"] != "ok":
            return finish(result["status"])
    # Feasibility must be a single step from True to False along kW.
    infeasible_seen = False
    for kw, result in sorted(trials.items()):
        if result["feasible"] and infeasible_seen:
            return finish("nonmonotonic")
        infeasible_seen |= not result["feasible"]
    lower = max(kw for kw, result in trials.items() if result["feasible"])
    upper = min(kw for kw, result in trials.items() if not result["feasible"])
    while upper - lower > tolerance_kw:
        middle = (lower + upper) / 2
        result = trial(middle)
        if result["status"] != "ok":
            return finish(result["status"], lower, upper)
        if result["feasible"]:
            lower = middle
        else:
            upper = middle
    return finish("ok", lower, upper)
