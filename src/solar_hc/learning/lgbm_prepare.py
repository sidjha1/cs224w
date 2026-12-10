"""Export features + labels + split info to a plain .npz (no LightGBM imported here).

    python -m solar_hc.learning.lgbm_prepare
    python -m solar_hc.learning.lgbm_prepare --splits configs/splits/holdout_GSO.json
"""
import argparse

import numpy as np

from .evaluate import DEFAULT_DATASET, REPO, load_index
from .lgbm_baseline import build_features


def main():
    """Compute node and tree-path features for every labeled bus and save them as a plain .npz for LightGBM."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    args = parser.parse_args()
    index = load_index(args.dataset, args.splits)
    X, names = build_features(index)
    out = REPO / "runs" / "features" / f"prepared_{index.splits_name}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, names=np.array(names), y=index.y, s=index.s, node=index.node,
                        split=index.split, samples=np.array(index.samples),
                        dataset_id=index.dataset_id, splits_name=index.splits_name)
    print(f"dataset {index.dataset_id}, splits {index.splits_name}: wrote {out}")


if __name__ == "__main__":
    main()
