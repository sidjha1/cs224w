#!/usr/bin/env python3
"""Data-scaling splits: train on a fraction of the release train feeders.

val and test are exactly the release val/test, so every scaling run is scored
on the same feeders as the main results. Dropped train feeders are "unused"
(never loaded). Subsets are stratified by region and nested
(10% ⊂ 25% ⊂ 50% ⊂ 100% = release), seeded, so they're identical on every machine.

    python3 scripts/make_scaling_splits.py   # writes configs/splits/scale_<pct>.json
"""
import json
import math
from pathlib import Path
import random

REPO = Path(__file__).resolve().parents[1]
RELEASE = REPO / "data" / "training-corpus-2026-12-09" / "splits.json"
OUT = REPO / "configs" / "splits"
FRACTIONS = (10, 25, 50)
SEED = 224


def main():
    """Write scale_<pct>.json for each fraction in FRACTIONS."""
    base = json.loads(RELEASE.read_text())
    by_region = {}
    for feeder in sorted(base["train"]):
        by_region.setdefault(feeder.split("_", 1)[0], []).append(feeder)
    rng = random.Random(SEED)
    for feeders in by_region.values():
        rng.shuffle(feeders)  # one fixed order per region; prefixes give nested subsets
    OUT.mkdir(parents=True, exist_ok=True)
    for pct in FRACTIONS:
        train = sorted(f for feeders in by_region.values() for f in feeders[:max(1, math.ceil(pct / 100 * len(feeders)))])
        split = {"description": f"Data scaling: {pct}% of release train feeders (stratified by region, nested); "
                                "val/test = release.",
                 "derived_from": "training-corpus-2026-12-09/splits.json", "train_fraction": pct / 100, "seed": SEED,
                 "train": train, "val": sorted(base["val"]), "test": sorted(base["test"]),
                 "unused": sorted(set(base["train"]) - set(train))}
        path = OUT / f"scale_{pct}.json"
        path.write_text(json.dumps(split, indent=1) + "\n")
        regions = {r: sum(f.startswith(r) for f in train) for r in sorted(by_region)}
        print(f"{path.relative_to(REPO)}: train {len(train)} {regions}, val {len(split['val'])}, "
              f"test {len(split['test'])}, unused {len(split['unused'])}")


if __name__ == "__main__":
    main()
