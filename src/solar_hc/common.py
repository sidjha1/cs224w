"""Small shared helpers: JSON I/O, content hashing, config loading and paths.

The config is the per-feeder JSON (e.g. ``configs/sfo_pilot.json``) that
every pipeline stage receives; ``load_config`` validates the physical limits
(voltage band in pu, kW search settings) once so later stages can trust them.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import threading


def read_json(path):
    """Load and return the JSON value stored at ``path``."""
    return json.loads(Path(path).read_text())


def write_json(path, value):
    """Atomic replacement: interrupted runs never leave partial JSON checkpoints."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.{os.getpid()}.{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(value):
    """Return a SHA-256 hex digest of a JSON-serializable value (key order independent).

    Used as a fingerprint so checkpoints are reused only for identical inputs.
    """
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sha256(path):
    """Return the SHA-256 hex digest of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_config(path):
    """Read a feeder config and validate its physical and search settings.

    Args:
        path: config JSON. ``data_dir`` inside it is resolved relative to the
            project root (the config's grandparent directory).

    Returns:
        The config dict with an absolute ``data_dir``.

    Raises:
        ValueError: if the voltage band (pu), the kW search settings
            (``0 < tolerance_kw < initial_kw <= ceiling_kw``), ``audit_points``,
            ``max_snapshot_attempts`` or the daytime hour window are invalid.
    """
    path = Path(path).resolve()
    config = read_json(path)
    # Relative data paths resolve from the project root, not the invoking directory.
    config["data_dir"] = str((path.parent.parent / config["data_dir"]).resolve())
    if not 0 < config["voltage_min_pu"] < config["voltage_max_pu"]:
        raise ValueError("Invalid voltage interval")
    if not 0 < config["tolerance_kw"] < config["initial_kw"] <= config["ceiling_kw"]:
        raise ValueError("Require 0 < tolerance < initial <= ceiling")
    if config["audit_points"] < 3:
        raise ValueError("audit_points must be >= 3")
    if "max_snapshot_attempts" in config and (not isinstance(config["max_snapshot_attempts"], int) or config["max_snapshot_attempts"] < 1):
        raise ValueError("max_snapshot_attempts must be a positive integer")
    lo, hi = config["daytime_hours"]
    if not 0 <= lo < hi < 24:
        raise ValueError("Invalid daytime window")
    return config


def paths(config):
    """Return ``(raw_dir, processed_dir)`` for the config's feeder under ``data_dir``."""
    root = Path(config["data_dir"])
    return root / "raw" / config["feeder_id"], root / "processed" / config["feeder_id"]
