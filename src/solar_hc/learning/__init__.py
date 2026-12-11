"""SweepGNN and supervised learning on curated feeder snapshots.

Modules:
    data        load/validate ``graph.pt`` exports, ``TreeBatch`` collation, splits, feature stats.
    model       SweepGNN (original tensor implementation) and checkpoint loading.
    sweep_pyg   the same SweepGNN as PyG ``MessagePassing`` layers (``PyGSweepGNN``).
    pyg         ``to_pyg`` conversion and the GCN / GraphSAGE / GATv2 / GINE baselines (``MPNN``).
    train       SweepGNN training loop and shared loss functions.
    train_pyg   training loop for the PyG baselines.
    evaluate    shared prediction-file format and scorer (per-feeder metrics, bootstrap CIs).
    baselines, lgbm_baseline, lgbm_prepare   non-graph reference models.
"""

from .model import SweepGNN

__all__ = ["SweepGNN"]
