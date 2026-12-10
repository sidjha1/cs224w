"""Non-graph reference baselines in the shared prediction format.

    python -m solar_hc.learning.baselines median --out runs/median/predictions.csv.gz
    python -m solar_hc.learning.evaluate score runs/median/predictions.csv.gz --model train-median

Every baseline is fit on train nodes only and predicts every labeled node
(train, val and test), so the same file can be scored on any split.
"""
from __future__ import annotations

import argparse

import numpy as np

from .evaluate import DEFAULT_DATASET, load_index, write_predictions


def median(index):
    """Predict the median training label everywhere: the floor any model must beat."""
    value = float(np.median(index.y[index.select("train")]))
    return np.full(len(index.y), value)


def depth_median(index):
    """Median training label per tree-depth bin: 'graph position' without learning."""
    groups = index.group_values("depth_bin")
    train = index.select("train")
    fallback = float(np.median(index.y[train]))
    table = {g: float(np.median(index.y[train & (groups == g)])) for g in set(groups[train])}
    return np.array([table.get(g, fallback) for g in groups])


BASELINES = {"median": median, "depth-median": depth_median}


def main(argv=None):
    """Fit a non-learned reference (e.g. the train median) and write its predictions file."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline", choices=sorted(BASELINES))
    parser.add_argument("--out", required=True)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--splits", help="Fit on this split file's train set, e.g. configs/splits/holdout_GSO.json")
    args = parser.parse_args(argv)
    index = load_index(args.dataset, args.splits)
    prediction = BASELINES[args.baseline](index)
    path = write_predictions(args.out, [index.samples[i] for i in index.s], index.node, prediction, index.y)
    print(f"wrote {len(prediction)} predictions to {path}")


if __name__ == "__main__":
    main()
