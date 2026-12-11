# GNN baseline test MAE (kW)

| Model | Seed 0 | Seed 1 | Seed 2 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|
| GraphSAGE (8 layers) | 11.97 | 11.60 | 12.40 | 11.99 | 0.40 |
| GATv2 (16 layers) | 11.08 | 9.92 | 11.56 | 10.85 | 0.84 |
| GINE (16 layers) | 8.29 | 9.35 | 8.99 | 8.88 | 0.54 |

## Regional holdouts (seed 0)

Paired scores use identical release-test feeders from the named region. Gap is holdout-trained minus release-trained MAE.

| Model | Region | All held-out feeders | Paired release | Paired holdout | Gap |
|---|---|---:|---:|---:|---:|
| GraphSAGE (8 layers) | AUS | 14.86 | 14.14 | 18.99 | +4.85 |
| GraphSAGE (8 layers) | GSO | 23.15 | 8.27 | 10.82 | +2.55 |
| GraphSAGE (8 layers) | SFO | 16.97 | 11.78 | 18.38 | +6.60 |
| GATv2 (16 layers) | AUS | 12.68 | 15.56 | 17.19 | +1.63 |
| GATv2 (16 layers) | GSO | 17.21 | 9.54 | 10.14 | +0.59 |
| GATv2 (16 layers) | SFO | 12.33 | 8.61 | 12.42 | +3.81 |
| GINE (16 layers) | AUS | 14.26 | 11.79 | 18.39 | +6.60 |
| GINE (16 layers) | GSO | 14.63 | 7.12 | 6.84 | -0.28 |
| GINE (16 layers) | SFO | 8.28 | 6.35 | 8.27 | +1.92 |

The release models were selected by validation MAE over 2, 4, 8, and 16 layers with seed 0. The table reports test MAE from the selected checkpoints across seeds 0, 1, and 2. Each regional holdout used the selected depth and seed 0. Runs used CPU or CUDA.

**Training settings** (from the run configs in the W&B project `sidjha1/cs224w-solar-hc`, all 48 runs): L1 loss on kW, hidden 64, lr 1e-3, no edge weights, max 150 epochs, early stopping patience 20 on validation MAE. Every run stopped early; none reached 150 epochs. Best epochs for the headline models: GraphSAGE-8 53/82/56, GATv2-16 86/104/15, GINE-16 89/28/27 (seeds 0/1/2). GCN and SweepGNN used L1 on log1p(kW), max 300 epochs, patience 40, so mae_log comparisons between the two groups mix architecture with loss and budget.

The shared figure data includes nine release prediction columns and the paired regional scores for these models. After regenerating Jaden's base tables, run `python3 scripts/export_gnn_plot_data.py /path/to/training-worktree` to add the GNN columns and rows using the predictions referenced in the score JSONs.

## Inference time

Timed with the other models on the same 200 test graphs; see finding 8 in
[sweepgnn_results.md](sweepgnn_results.md) (`scripts/time_gnns.py`, `docs/figures/data/timing_gnns.json`).
One graph at a time, 1 thread, file loading included: GraphSAGE 3.0 ms, GATv2 9.4 ms, GINE 5.4 ms per graph.
Batches of 32 graphs, 4 threads, graphs in memory: 0.7–0.8, 5.7 and 2.6–2.7 ms per graph.

GCN, SweepGNN and down-only SweepGNN are added to the same figure data by
`python3 scripts/export_sweepgnn_plot_data.py /path/to/checkout/with/runs` (columns `pred_gcn_l8_s*`,
`pred_sweepgnn_s*`, `pred_sweepgnn_down_s*`; models `gcn_l8`, `sweepgnn`, `sweepgnn_down` in `holdout_paired.csv`).
It selects the final 300-epoch runs the same way as `scripts/report_tables.py`.
