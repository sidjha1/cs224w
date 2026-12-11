#!/usr/bin/env python3
"""Leave-one-region-out splits derived from the release split.

For held-out region R (AUS, GSO, SFO), two files share the same train/val:
  train = release train feeders outside R
  val   = release val feeders outside R   (model selection never sees R)
  release test feeders outside R are "unused" (never loaded, never trained on)

  holdout_<R>.json         test = ALL feeders of R (more feeders, tighter CIs). Train with this one.
  holdout_<R>_paired.json  test = R's release test feeders only (the rest of R is "unused").
                           These are the same feeders as R's slice of the normal test set,
                           for a paired in-distribution vs holdout comparison. Scoring only:
                           the model trained with holdout_<R>.json is the same model.

    python3 scripts/make_region_splits.py   # writes configs/splits/holdout_<R>[_paired].json
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RELEASE = REPO / "data" / "training-corpus-2026-12-09" / "splits.json"
OUT = REPO / "configs" / "splits"
REGIONS = ("AUS", "GSO", "SFO")


def region(feeder):
    """Region code (AUS / GSO / SFO): the prefix of a feeder id such as 'SFO_P2R_...'."""
    return feeder.split("_", 1)[0]


def main():
    """Write holdout_<R>.json and holdout_<R>_paired.json for each region."""
    base = json.loads(RELEASE.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    for held in REGIONS:
        common = {
            "derived_from": "training-corpus-2026-12-09/splits.json",
            "held_out_region": held,
            "train": sorted(f for f in base["train"] if region(f) != held),
            "val": sorted(f for f in base["val"] if region(f) != held),
        }
        everything = sorted(f for k in ("train", "val", "test") for f in base[k] if region(f) == held)
        release_test = sorted(f for f in base["test"] if region(f) == held)
        # Test feeders of the other regions stay out entirely, so train/val match the release.
        other_test = [f for f in base["test"] if region(f) != held]
        variants = {
            f"holdout_{held}": {"description": f"Train/val without {held}; test = all {held} feeders.",
                                **common, "test": everything, "unused": sorted(other_test)},
            f"holdout_{held}_paired": {"description": f"Same train/val as holdout_{held}; test = release test "
                                                      f"feeders of {held} (paired with the in-distribution test).",
                                       **common, "test": release_test,
                                       "unused": sorted((set(everything) - set(release_test)) | set(other_test))},
        }
        for name, split in variants.items():
            path = OUT / f"{name}.json"
            path.write_text(json.dumps(split, indent=1) + "\n")
            print(f"{path.relative_to(REPO)}: " + ", ".join(f"{k} {len(split[k])}" for k in ("train", "val", "test", "unused")))

if __name__ == "__main__":
    main()
