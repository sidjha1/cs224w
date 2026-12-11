# Non-graph baselines (LightGBM with tree-path features, node-only LightGBM, MLP)

Test-set results use the frozen release split (dataset `c27159dbfbae`). Hyperparameters were essentially not tuned. For `lgbm-tree` only, one small check on the validation split (seed 0): raw vs log1p target (val MAE 12.24 vs 12.18 kW) and num_leaves 31/63/127 (11.58 / 12.18 / 12.25 kW). 31 leaves was 0.6 kW better on val, which is within the CI and single-seed noise, so the defaults below were kept for all models and variants. `lgbm-node`, the MLP, and the ablation variants had no separate check, so the tree model got slightly more attention than the others.
All runs use the defaults below. 3 seeds per model; the table shows mean ± std over seeds.

## Models

| name | inputs | notes |
|---|---|---|
| `lgbm-tree` | 15 node features + 19 tree-path features | LightGBM, L1 objective on log1p(kW) |
| `lgbm-node` | the 15 node features only | same model, no tree information |
| `mlp` | the 15 node features only | 3 x 256 ReLU, AdamW lr 1e-3, wd 1e-4, no dropout, no schedule, batch 1024, L1 on log1p(kW), early stopping on val (patience 10) |

LightGBM defaults: learning rate 0.05, 63 leaves, min_data_in_leaf 100, bagging 0.8, feature_fraction 0.8,
early stopping on val (patience 100). The MLP applies sign(x)*log1p(|x|) and then standardizes with train statistics.

### Tree-path features (`graph_features` in `src/solar_hc/learning/lgbm_baseline.py`)
- **Downward pass (root to leaves):** cumulative resistance and reactance (max over phases) from the substation,
  cumulative line length, number of transformers and regulators on the path, cumulative transformer XHL %,
  minimum current rating and minimum kVA rating on the path.
- **Upward pass (leaves to root):** total load kW/kvar, existing PV kW, number of loads, subtree size below each node, and number of children.
- **Local edge features:** resistance, reactance, length, amps, kVA of the incoming edge.
- Nodes are processed level by level using `depth`, so parents are always handled before children.
- Sanity check: Spearman correlation with the label is negative for cumulative r/x (-0.48/-0.41), as DistFlow predicts.

## Reproduce

    .venv/bin/python -m solar_hc.learning.lgbm_prepare                         # features -> runs/features/prepared_release.npz
    .venv/bin/python scripts/lgbm_fit.py --features tree --seed 0              # or --features node
    .venv/bin/python scripts/mlp_fit.py --seed 0
    .venv/bin/python -m solar_hc.learning.evaluate score runs/release/lgbm_tree_s0/predictions.csv.gz --model lgbm-tree --seed 0
    # region holdout: prepare with --splits configs/splits/holdout_GSO.json, then pass --splits-name holdout_GSO to the fit scripts

Why two programs: PyTorch and LightGBM each bundle an OpenMP runtime and crash when loaded in one process on macOS
(`OMP: Error #15`; the `KMP_DUPLICATE_LIB_OK` workaround gave a segfault). `lgbm_prepare` (PyTorch) exports a plain `.npz`,
and `scripts/lgbm_fit.py` (LightGBM, no torch) reads it.

## Test results (release split, 3 seeds)

| model | MAE kW | mae_log | within 20% | false approval @50 kW |
|---|---|---|---|---|
| lgbm-tree | 9.02 ± 0.57 | 0.0563 | 0.933 | 0.0572 |
| mlp | 24.7 ± 0.69 | 0.287 | 0.550 | 0.0107 |
| lgbm-node | 25.3 ± 0.27 | 0.286 | 0.548 | 0.0054 |
| train-median | 95.1 | 0.668 | 0.374 | n/a |

- Tree-path features cut MAE from about 25 kW to 9 kW and mae_log from 0.29 to 0.056. The MLP and node-only LightGBM tie.
- Among these four models, `lgbm-tree` has the highest false-approval rate at 50 kW (5.7%; the ablation variants `lgbm-abl-local` and `lgbm-abl-local_down` below are higher, about 7%). Report false and missed approvals next to MAE.
- Caveat: `in_amps` and `in_r_ohm` (local edge features) rank high in feature importance, so not all of the gain comes from
  walking the tree. An ablation with local edge features only has not been run.
- As in the GCN note, buses >= 1 MW are under 1% of buses but carry about 70% of the tree model's kW error (about a third for the node-only models).

## Region holdout (3 seeds; paired = same release-test feeders of the held-out region)

| region | normal model MAE (paired) | holdout model MAE (paired) | gap |
|---|---|---|---|
| AUS (19 feeders) | 11.6 ± 1.0 | 16.5 ± 3.6 | +4.9 kW |
| GSO (9 feeders) | 9.47 ± 0.37 | 10.3 ± 0.89 | +0.8 kW |
| SFO (31 feeders) | 7.17 ± 0.84 | 6.88 ± 0.15 | -0.3 kW |

Seed-0 paired feeder bootstrap (`evaluate compare`): the AUS MAE gap is +5.5 kW [+1.7, +10.0]; GSO and SFO MAE gaps are ties.
mae_log is significantly worse for the holdout model in all three regions, and within_20pct is significantly lower
(for example SFO 0.943 to 0.913). The model generalizes with a small, consistent loss on typical buses; kW MAE can hide this.

Main holdout numbers (all feeders of the region, holdout-trained): lgbm-tree 13.4 / 16.2 / 9.04 kW (AUS / GSO / SFO),
versus about 23.5 to 34 kW for the node-only models.

Caveats: holdout models train on fewer feeders (185 / 231 / 132 vs 274), so part of the gap is data size. Holding out GSO also
removes all industrial feeders. The GSO paired set has only 9 feeders, so its CI is wide.

## Speed comparison (lgbm-tree vs OpenDSS)

200 random test graphs (seed 0), about 86 labeled buses each, run on an Apple M5 MacBook Air, CPU only.
Time covers loading graph.pt, building features, and predicting every labeled bus.

| setting | ms per graph | speedup vs OpenDSS |
|---|---|---|
| 1 thread, with file loading | 4.1 | ~2,900x |
| 4 threads, with file loading | 2.1 | ~5,600x |
| 4 threads, graph already in memory | 1.1 | ~10,900x |

OpenDSS label search (`search_seconds` in `dataset_manifest.json`) averages 11.92 s per graph on the same graphs
(about 0.14 s per bus on the test graphs; across all 7,334 manifest graphs, 20.9 power-flow solves per bus at about 6.1 ms per solve pooled, with per-graph cost ranging from 0.1 to 15.9 ms per solve at p5 to p95). Caveats: the OpenDSS timings come from the machine that
generated the corpus (hardware not recorded here); graph files were likely in the OS cache; building a graph from a raw
circuit is not counted. Scripts: `scripts/time_prepare.py`, `scripts/time_predict.py`.

## Feature-group ablation (LightGBM, same settings, 3 seeds, test)

Groups: node (15), local = incoming-edge features (5), path = root-to-bus features (8), down = downstream-subtree features (6).
Script: `scripts/lgbm_ablate.py`.

| features | MAE kW | mae_log | within 20% |
|---|---|---|---|
| node | 25.3 ± 0.27 | 0.286 | 0.548 |
| node + local | 23.6 ± 0.09 | 0.230 | 0.634 |
| node + local + down | 23.1 ± 0.64 | 0.229 | 0.632 |
| node + path | 8.9 ± 0.04 | 0.0805 | 0.884 |
| node + local + path | 8.7 ± 0.49 | 0.0565 | 0.934 |
| all (`lgbm-tree`) | 9.02 ± 0.57 | 0.0563 | 0.933 |

- The root-to-bus path features account for essentially all of the gain. The incoming edge alone adds little kW MAE (25.3 to 23.6), though it improves mae_log and within_20pct somewhat; the downstream subtree adds nothing; the path features add far more.
- Paired feeder bootstrap, seed 0 (59 feeders), full vs node + local: MAE 8.6 vs 23.5 kW, difference -14.9 kW [-21.0, -9.9].
- node + path, node + local + path, and the full model are tied on kW MAE (seed spread up to 0.57 kW). Path-only is worse on mae_log and within_20pct but has a lower RMSE (82.5 vs 143 kW); we have not investigated why.
- Caveat: groups overlap (the min-rating-on-path features include the incoming edge's own rating), and group ablations are not attributions.

Note on constant columns: 8 of the 34 columns have zero variance in the exported data (phase_1, phase_2, is_root, is_load,
is_transformer_terminal, is_regulator_terminal, n_regulators_on_path, in_kva). So the informative group sizes are
node 9, local 4, path 7, down 6. They carry no information, so the ablation conclusions are unaffected.

## Feeder-level uncertainty (test, 59 feeders, 4,000 feeder-bootstrap resamples, mean of 3 seeds)

Script: `scripts/bootstrap_ci.py`; output: `docs/figures/data/bootstrap_ci.csv`. Seed std in the earlier tables (0.04 to 0.7 kW) understates absolute uncertainty: feeder-level CI half-widths are roughly 7x (lgbm-tree) to 90x (node + local) larger. Paired differences are much tighter. CIs do not include training-set variability (one fixed split).

| model | MAE kW [95% CI] | mae_log [95% CI] |
|---|---|---|
| lgbm-tree | 9.03 [5.54, 13.29] | 0.0563 [0.0481, 0.0652] |
| lgbm-node | 25.25 [17.84, 34.17] | 0.2864 [0.2442, 0.3271] |
| mlp | 24.71 [17.44, 33.52] | 0.2871 [0.2455, 0.3273] |
| node + local | 23.60 [16.00, 32.64] | 0.2295 [0.1924, 0.2657] |
| node + path | 8.90 [6.11, 12.13] | 0.0805 [0.0692, 0.0925] |
| node + local + down | 23.07 [15.65, 31.63] | 0.2291 [0.1918, 0.2653] |
| node + local + path | 8.70 [5.33, 12.85] | 0.0565 [0.0481, 0.0655] |

Paired differences A - B (negative = A better):

| A - B | MAE kW | mae_log |
|---|---|---|
| tree - node | -16.2 [-22.1, -11.5] | -0.230 [-0.271, -0.188] |
| tree - mlp | -15.7 [-21.3, -11.0] | -0.231 [-0.271, -0.189] |
| local - node | -1.7 [-3.6, +0.4] | -0.057 [-0.075, -0.040] |
| path - local | -14.7 [-20.8, -9.6] | -0.149 [-0.190, -0.109] |
| local+down - local | -0.5 [-1.3, +0.3] | -0.0004 [-0.0010, +0.0001] |
| local+path - tree | -0.3 [-1.0, +0.3] | +0.0002 [-0.0002, +0.0006] |
| local+path - path | -0.2 [-1.7, +2.0] | -0.024 [-0.030, -0.019] |

The incoming edge alone improves mae_log but not kW MAE (interval includes zero). Downstream features show no detectable effect. Dropping them (local+path) is indistinguishable from the full model.

## num_leaves robustness (validation only, mean over 3 seeds)

Script: `scripts/lgbm_leaves_sweep.py`. Val MAE in kW:

| features | 15 | 31 | 63 (default) | 127 |
|---|---|---|---|---|
| node | 27.15 | 26.94 | 27.31 | 27.49 |
| node + local | 25.49 | 25.87 | 27.08 | 26.90 |
| node + path | 11.10 | 10.84 | 11.07 | 12.21 |
| node + local + path | 10.30 | 11.00 | 11.57 | 12.48 |
| all | 11.08 | 11.21 | 11.99 | 12.31 |

The ablation ordering holds at every leaf count (node/local 25-27.5 kW, path-containing sets 10-12.5 kW). Smaller trees are slightly better on val for local, local+path and all (up to 1.6 kW; seed std 0.3-1.3), so the default-settings results may be up to about 1 kW pessimistic for those variants. Defaults were kept for the main tables; a 15-leaf sensitivity run of lgbm-tree is reported separately.

## Sensitivity: lgbm-tree with num_leaves=15 (3 seeds, test)

Chosen from the validation-only sweep above, scored on test once. Defaults remain the main result.

| model | MAE kW | RMSE kW | mae_log | within 20% | false approval @ 50 kW |
|---|---|---|---|---|---|
| lgbm-tree (63 leaves) | 9.02 ± 0.57 | 144 ± 1.9 | 0.0563 | 0.933 | 0.0572 |
| lgbm-tree-leaves15 | 7.93 ± 0.26 | 130 ± 2.3 | 0.0550 | 0.934 | 0.0642 |

Smaller trees lower the 3-seed mean kW MAE by about 1.1 kW and RMSE by about 14 kW, leave within_20pct unchanged, lower mae_log slightly (0.0563 to 0.0550), and raise the false-approval rate (5.7% to 6.4%). Paired feeder bootstrap, seed 0 only (15 leaves minus 63 leaves): MAE -0.63 kW [-1.31, -0.009], RMSE -17 [-28, -2.5], mae_log -0.0015 [-0.0025, -0.0005]. The MAE interval barely excludes zero and seed 0 shows a smaller gain than the 3-seed mean, so treat the kW improvement as small. The tuned baseline still trails SweepGNN on mae_log (0.015) and false approvals (about 0.5%). Gain importances (e.g. in_amps 24%, min_kva_on_path 24%) are not evidence of which features matter; use the ablation for that.

## Paired comparison with GNN columns (test, 59 feeders, mean of 3 seeds)

Script: `scripts/bootstrap_vs_gnn.py` on the plot-data file from `sid/gnn-results`, which has `pred_sage_l8`, `pred_gatv2_l16` and `pred_gine_l16` columns (PyG message-passing models from `docs/gnn_baselines.md`: sage_l8 = GraphSAGE, 8 layers; gatv2_l16 = GATv2, 16 layers; gine_l16 = GINE, 16 layers; depth chosen on validation MAE among 2/4/8/16 layers, seed 0. By the constructor calls in pyg.py, GATv2 and GINE receive edge features and GraphSAGE does not. Their W&B run configs show kW-L1 loss, max 150 epochs, patience 20); the file now also has gcn_l8, sweepgnn and sweepgnn_down columns (down-only, probably the e300 run). `lgbm_tree` is the default 63-leaf model. Differences are GNN minus lgbm_tree; negative means the GNN is better.

| model | MAE kW [95% CI] | mae_log [95% CI] | MAE diff | mae_log diff |
|---|---|---|---|---|
| lgbm_tree | 9.02 [5.54, 13.29] | 0.0563 [0.0481, 0.0652] | | |
| sage_l8 | 11.99 [7.46, 17.57] | 0.0784 [0.0683, 0.0887] | +2.97 [+0.41, +6.21] | +0.022 [+0.010, +0.034] |
| gatv2_l16 | 10.85 [6.03, 16.54] | 0.0276 [0.0251, 0.0303] | +1.83 [-0.55, +4.49] | -0.029 [-0.038, -0.021] |
| gine_l16 | 8.88 [4.89, 13.93] | 0.0281 [0.0252, 0.0314] | -0.15 [-2.36, +2.40] | -0.028 [-0.037, -0.020] |

On kW MAE, lgbm_tree is indistinguishable from gatv2_l16 and gine_l16; sage_l8 is slightly worse. On mae_log the two best GNNs are about 2x better. One fixed split; no correction for multiple comparisons.

## Error by depth: lgbm_tree vs gatv2_l16 and gine_l16 (mae_log, test, mean of 3 seeds)

Source: Sid's plot-data file (`pred_gatv2_l16`, `pred_gine_l16`). Gap = mae_log(lgbm_tree) minus mae_log(GNN); positive means the GNN is better. 95% feeder-bootstrap intervals, resampled within each depth bin.

| depth (hops) | feeders | gine_l16 gap | gatv2_l16 gap |
|---|---|---|---|
| 0-8 | 59 | +0.008 [+0.002, +0.015] | +0.008 [+0.001, +0.015] |
| 9-16 | 52 | +0.018 [+0.013, +0.024] | +0.018 [+0.012, +0.025] |
| 17-32 | 49 | +0.033 [+0.023, +0.043] | +0.033 [+0.023, +0.044] |
| 33+ | 40 | +0.034 [+0.021, +0.049] | +0.036 [+0.023, +0.050] |

Both GNNs are better than lgbm_tree at every depth, and the result is the same on buses with labels under 200 kW. The gap grows from shallow buses to about 17 hops and then levels off. The GNNs' own mae_log is flat across depth (about 0.025 to 0.030), while lgbm_tree's rises from 0.029 to 0.064. Different numbers of feeders contribute to each bin, so the growth may partly reflect feeder composition. Why the path features lose accuracy on deep buses was not tested. These are GNN columns other than SweepGNN. The 15-leaf lgbm_tree was not included.

### Added: GCN and SweepGNN columns (same file, same method)

Differences are model minus lgbm_tree; negative means the model is better. lgbm_tree is the default 63-leaf model.

| model | MAE kW [95% CI] | mae_log [95% CI] | MAE diff | mae_log diff |
|---|---|---|---|---|
| gcn_l8 | 12.45 [7.25, 18.89] | 0.0593 [0.0512, 0.0680] | +3.43 [+0.76, +6.62] | +0.003 [-0.009, +0.014] |
| sweepgnn | 11.18 [6.00, 17.25] | 0.0153 [0.0134, 0.0177] | +2.16 [-0.42, +5.06] | -0.041 [-0.050, -0.033] |
| sweepgnn_down | 7.45 [3.84, 12.02] | 0.0184 [0.0162, 0.0213] | -1.58 [-3.75, +0.71] | -0.038 [-0.046, -0.030] |

On kW MAE, SweepGNN and its down-only variant are statistically tied with lgbm_tree; the tuned GCN is slightly worse. On mae_log, SweepGNN is about 3.7x lower than lgbm_tree and the interval excludes zero; the GCN ties lgbm_tree. Path features therefore match a plain GCN but not SweepGNN on typical-bus accuracy. These are seed means with one fixed split and no multiple-comparison correction.

### SweepGNN against the other models (paired, same method)

Script: `scripts/bootstrap_sweepgnn_vs_gnn.py`. Differences are SweepGNN minus the model; negative means SweepGNN is better. 95% feeder-bootstrap intervals, mean of 3 seeds, test split.

| vs | MAE kW | mae_log |
|---|---|---|
| gine_l16 | +2.31 [-0.36, +5.29] | -0.0128 [-0.0146, -0.0110] |
| gatv2_l16 | +0.33 [-1.13, +2.01] | -0.0123 [-0.0135, -0.0111] |
| sage_l8 | -0.81 [-3.04, +1.77] | -0.063 [-0.072, -0.054] |
| gcn_l8 | -1.27 [-3.57, +1.05] | -0.044 [-0.051, -0.037] |
| sweepgnn_down | +3.74 [+1.00, +6.81] | -0.0031 [-0.0044, -0.0020] |

SweepGNN has lower mae_log than every other model (about 45% lower than gine_l16 and gatv2_l16). On kW MAE it is statistically tied with the four other GNNs; the down-only variant has lower kW MAE (the full model is 3.7 kW worse) but higher mae_log. The comparison does not identify why SweepGNN wins. SweepGNN and gcn_l8 were trained with log-L1 loss, up to 300 epochs, patience 40. sage/gatv2/gine were trained with kW-L1 loss, max 150 epochs, patience 20 (confirmed from the configs of all 48 runs in the W&B project sidjha1/cs224w-solar-hc; all stopped early). SweepGNN's own ablation found kW-L1 gives about 1.7x worse mae_log (seed 0), close to the ratio between gine_l16/gatv2_l16 and SweepGNN (about 1.8x), so loss alone could account for much of the mae_log gap. A matched rerun of GINE-16 with log-L1 (`gine-l16-log`, 3 seeds, docs/gnn_baselines.md) confirms this: its mae_log falls from 0.028 to 0.0166, close to SweepGNN's 0.0153, and its kW MAE rises from 8.9 to 10.0. The 3-seed GCN comparison at equal budget showed the log loss improving kW MAE by 1.6 kW (validation), so the effect of the loss on kW MAE depends on the model. One fixed split, seed means, no multiple-comparison correction.

### Observation: mae_log tracks edge-feature access (not a controlled test)

sage_l8 (no edge input) 0.078; gcn_l8 (scalar admittance weight only) 0.059; gatv2_l16 and gine_l16 (full edge vector) 0.028; SweepGNN (full edge vector, exact sweeps) 0.015. This agrees with the SweepGNN no-edges ablation (mae_log rises about 4x to the GCN's level) and with the incoming-edge feature group in the LightGBM ablation (mae_log -0.057 [-0.075, -0.040], no detectable kW gain). The models also differ in depth (8 vs 16 layers), and sage/gatv2/gine used kW-L1 with a shorter budget than SweepGNN, so edge features are a candidate explanation, not an established one. A controlled test would train gine_l16 with edge features zeroed under the same loss and budget.
