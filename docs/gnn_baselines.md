# GNN baseline experiments

## Final log-L1 baselines used in the blog

We swept 2, 4, 8 and 16 layers with seed 0 and selected each model by validation MAE in kW. We evaluated the selected depth with seeds 0, 1 and 2 on the release split and on each of the three regional holdouts. The table shows release test means and sample standard deviations.

| Model | Layers | Test MAE (kW) | Mean absolute log error |
|---|---:|---:|---:|
| GraphSAGE | 8 | 12.90 ± 0.29 | 0.0570 ± 0.0029 |
| GATv2 | 16 | 10.76 ± 0.73 | 0.0190 ± 0.0027 |
| GINE | 8 | 10.17 ± 0.93 | 0.0216 ± 0.0017 |

The [depth sweep](figures/data/log-l1/depth_sweep.csv) records validation scores for every candidate. The [per-seed metrics](figures/data/log-l1/metrics.csv) cover the release, whole-region holdout and paired-region evaluations. The raw score records in [results](../results) use model IDs `sage-l8-logl1`, `gatv2-l16-logl1` and `gine-l8-logl1`. In the [shared predictions CSV](figures/data/test_predictions.csv.gz), the nine new columns have names ending in `_logl1_s0`, `_logl1_s1` or `_logl1_s2`.

For example, to train the selected release GINE with seed 0 on the frozen dataset:

```sh
python -m solar_hc.learning.train_pyg --model gine --layers 8 --seed 0 --loss log_l1 --hidden 64 --epochs 150 --patience 20 --batch-size 32 --lr 0.001 --weight-decay 0.0001 --device cuda --threads 3
```

Use `--splits configs/splits/holdout_AUS.json` (or GSO or SFO) and a separate `--out` directory for each regional run. [Rebuild the figures from the committed scores](../README.md#reproduce-the-core-test-figures).

## Earlier kW-L1 experiments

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

## GINE-16 retrained with log-L1 (`gine-l16-log`)

To remove that confound for the strongest baseline, GINE-16 was retrained with L1 on log1p(kW), max 300 epochs, patience 40 (the GCN/SweepGNN budget), everything else as above, seeds 0-2 (`runs/release/gine_log`, CPU, about 49 s/epoch; stopped at epochs 110-125, best at 70-99). Test, mean over 3 seeds:

| Model | Loss | MAE kW | RMSE kW | mae_log | Within 20% | False appr. 50 / 100 kW | Missed appr. 50 kW |
|---|---|---:|---:|---:|---:|---:|---:|
| GINE-16 | kW-L1 | 8.88 | 147 | 0.028 | 98.9% | 0.7% / 3.9% | 1.2% |
| GINE-16 | log-L1 | 9.97 | 162 | 0.0166 | 99.3% | 0.5% / 0.9% | 1.0% |
| SweepGNN | log-L1 | 11.18 | 161 | 0.0153 | 99.4% | 0.5% / 0.5% | 0.7% |
| Down-only SweepGNN | log-L1 | 7.45 | 122 | 0.0184 | 99.4% | 0.5% / 2.3% | 1.4% |

Per-seed GINE-16 log-L1: MAE 9.63 / 10.01 / 10.28 kW, mae_log 0.0165 / 0.0156 / 0.0177.

Paired feeder bootstrap on test, same seed (`evaluate compare`):

- **Down-only SweepGNN vs GINE log-L1, kW MAE:** -2.8, -2.3, -2.5 kW; P(down-only better) 0.997, 0.942, 0.983. mae_log is mixed: down-only better on seeds 0 and 2, worse on seed 1.
- **SweepGNN vs GINE log-L1:** mae_log -0.0013, -0.0005, -0.0022, P(SweepGNN better) 0.999, 0.73, 1.000. kW MAE +1.7, +1.3, +0.7 kW, with all intervals including 0.

**Reading.** With the loss matched, the log loss halves GINE's mae_log (0.028 to 0.017) and costs about 1.1 kW of MAE, the same trade SweepGNN showed. The earlier 1.8x mae_log gap between SweepGNN and GINE was mostly the loss. With the loss matched, SweepGNN keeps a small mae_log edge (about 8%) and GINE has a small, non-significant kW edge. Down-only SweepGNN keeps the lowest kW MAE, by about 2.5 kW against GINE log-L1, consistent across all three seeds. This earlier comparison retrained GINE alone.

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
