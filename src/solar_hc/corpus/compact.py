"""Retain exact sampled source rows for replay; release disposable annual inputs.

Original DSS/CSV SHA256s and URLs remain in original_manifest.json. Derived
LoadShapes use a compact time axis whose mapping is explicit in manifest.json.
Saved snapshots contain the physical P/Q, PV weather/dispatch and control state,
so replay never mistakes a compact row number for an annual profile index.
"""
from copy import deepcopy
import hashlib
from pathlib import Path
import re
import shutil

from ..common import paths, read_json, sha256, write_json
from ..simulator import Simulator
from .selection import feeder_config
from .snapshots import schedule


def compact_feeder(config, feeder):
    """Shrink a finished feeder's sources to the sampled time points and prune raw files.

    For each scenario, copies the source files into ``<output_dir>/replay``,
    keeping only the annual 15-minute profile rows used by the snapshot
    schedule (35040 rows -> a few dozen) and rewriting ``npts`` in the DSS
    LoadShapes to match. It then replays one validated sample on the compact
    model and checks that the baseline is still feasible and the HC bracket
    (``hc_kw`` feasible, ``upper_bound_kw`` infeasible) is reproduced, before
    deleting this run's raw annual directory. Shared-cache entries are evicted
    only when free disk drops below 18 GiB.

    Args:
        config: Corpus settings (``selection.settings``).
        feeder: Feeder record from the corpus plan.

    Returns:
        ``{"evicted_cache_bytes": int}``.

    Raises:
        ValueError: If sources changed, have an unexpected format, or the
            compact replay does not reproduce the validated boundary.
    """
    root = Path(config["output_dir"])
    indices = sorted({i for slot in schedule(config, feeder["feeder_id"]) for i in slot["indices"]})
    originals = []
    for scenario in config["scenarios"]:
        cfg = feeder_config(config, feeder, scenario)
        raw, _ = paths(cfg)
        original = read_json(raw / "manifest.json")
        if not original.get("includes_profiles", True):
            raise ValueError("Cannot compact an incomplete source acquisition")
        replay_cfg = {**cfg, "data_dir": str(root / "replay" / scenario)}
        compact, _ = paths(replay_cfg)
        compact.mkdir(parents=True, exist_ok=True)
        records = {}
        for key, metadata in original["files"].items():
            src, dst = raw / key, compact / key
            dst.parent.mkdir(parents=True, exist_ok=True)
            if sha256(src) != metadata["sha256"]:
                raise ValueError(f"Original source changed before compaction: {key}")
            if key.lower().endswith(".csv"):
                rows = src.read_text().splitlines()
                if len(rows) != 35040:
                    raise ValueError(f"Unsupported source profile length during compaction: {key}")
                # Preserve decimal text exactly, avoiding a float32 conversion.
                content = '\n'.join(rows[i] for i in indices) + '\n'
            elif key.lower().endswith(".dss"):
                content = re.sub(r'(?i)\bnpts\s*=\s*35040\b', f'npts={len(indices)}', src.read_text())
            else:
                raise ValueError(f"Unsupported source type during compaction: {key}")
            temporary = dst.with_suffix(dst.suffix + ".tmp")
            temporary.write_text(content)
            temporary.replace(dst)
            records[key] = {"bytes": dst.stat().st_size, "sha256": sha256(dst)}
        write_json(compact / "original_manifest.json", original)
        write_json(compact / "manifest.json", {**original, "files": records, "derived": True,
                                              "annual_indices": indices, "purpose": "saved-snapshot replay; not an annual simulation"})
        completed = [read_json(p) for p in (root / "samples" / feeder["feeder_id"] / scenario).glob("*/sample.json")
                     if read_json(p)["status"] == "complete"]
        # Verify the compact model reproduces an already independently validated
        # boundary before deleting any raw annual files.
        simulator = Simulator(replay_cfg)
        if completed:
            sample = Path(completed[0]["graph_path"]).parent
            snapshot = read_json(sample / "snapshot.json")
            simulator.apply_snapshot(deepcopy(snapshot))
            if simulator.baseline["status"] != "ok" or not simulator.baseline["feasible"]:
                raise ValueError("Compact replay baseline differs")
            labels = read_json(sample / "labels.json")["buses"]
            bus, row = next((b, r) for b, r in labels.items() if r["status"] == "ok")
            simulator.set_injection_bus(bus)
            low, high = simulator.evaluate(row["hc_kw"]), simulator.evaluate(row["upper_bound_kw"])
            if low["status"] != "ok" or not low["feasible"] or high["status"] != "ok" or high["feasible"]:
                raise ValueError("Compact replay boundary differs")
        del simulator
        write_json(compact / "replay_config.json", replay_cfg)
        originals.append((raw, original))
    write_json(root / "jobs" / feeder["feeder_id"] / "compact.json", {
        "status": "verified", "annual_indices": indices,
        "note": "Original checksums retained; exact sampled CSV rows and all circuit definitions retained for replay"})
    # Only remove this run's regenerable raw directory. Original pilot files
    # and other runs remain untouched, even when they share hardlinked bytes.
    released = 0
    for raw, original in originals:
        if not raw.is_relative_to(root / "sources"):
            raise ValueError("Refusing to prune outside this run's source directory")
        shutil.rmtree(raw)
        # Retain the shared annual cache while space is plentiful. Evict only
        # this just-finished feeder's entries when free space drops below 18 GiB.
        if shutil.disk_usage(root).free < 18 * 1024**3:
            cache = root.parent / "smartds_source_cache"
            for key, record in original["files"].items():
                if not key.lower().endswith(".csv"):
                    continue
                name = hashlib.sha256((original["source_prefix"] + key).encode()).hexdigest()
                target = cache / name
                if target.exists() and sha256(target) == record["sha256"]:
                    released += target.stat().st_size
                    target.unlink()
                    (cache / (name + ".json")).unlink(missing_ok=True)
    return {"evicted_cache_bytes": released}
