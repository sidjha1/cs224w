"""Solar hosting-capacity (HC) labels and GNN models for distribution feeders.

The package has two halves:

* Data generation (this package's top-level modules plus ``corpus/`` and
  ``batch/``): download SMART-DS OpenDSS feeders (``source``), extract the
  radial bus tree (``graph``), sample an operating snapshot (``simulator``,
  ``pv``), bisect each customer bus's hosting capacity in kW (``search``,
  ``pipeline``), and export a PyG ``Data`` graph (``export``).
* Learning (``learning/``): datasets, the PyG GNN baselines, SweepGNN,
  non-graph baselines, training loops and evaluation.

"Independent addition" means each bus's label is the kW of new PV that bus
alone can host, with every other candidate bus left at its baseline.
"""

__version__ = "0.1.0"
