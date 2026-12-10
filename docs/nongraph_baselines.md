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
(about 0.14 s per bus). Caveats: the OpenDSS timings come from the machine that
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
