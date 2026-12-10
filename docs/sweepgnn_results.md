# SweepGNN vs GCN: final results, ablations, region holdout, data scaling

Dataset: release `training-corpus-2026-12-09` (392 feeders, 7,334 graphs, 625,160 labeled buses; scorer
dataset id `c27159dbfbae`), release splits 274 / 59 / 59 feeders. **All exact numbers are in
[results_tables.md](results_tables.md)**, generated from `results/*.json` by `scripts/report_tables.py`.
This page explains the protocol and what the numbers say.

## Protocol

- **Models.** SweepGNN (`solar_hc.learning.model.SweepGNN`): exact upward sweep (leaves → substation) and
  downward sweep (substation → leaves) on the radial feeder tree, hidden 64, edge features, sum aggregation.
  GCN: the tuned PyG baseline from [gcn_baseline.md](gcn_baseline.md) (8 layers, admittance edge weights,
  log-L1). Both use a 100·softplus kW head, AdamW lr 1e-3, weight decay 1e-4, batch 32, no dropout, no LR
  schedule, gradient clip 1, best-validation checkpoint.
- **Loss.** L1 on log1p(kW) (`log_l1`) for both models. It gives much better relative accuracy on
  the many small-HC buses for a small cost on the ≥1 MW tail (see the loss comparison under ablations).
- **Budget.** Headline, holdout runs: max 300 epochs, early stopping patience 40 on validation MAE.
  Data scaling: patience 80 (validation is noisier with less training data), max epochs 1500/600/300 for
  10/25/50% (the same number of optimizer steps as 300 epochs at 100%). Ablations: max 150 epochs, patience 20,
  all variants and their reference under the same budget.
- **Why these budgets.** The first overnight runs used 150 epochs, patience 20. Checking every validation
  curve showed 7/9 SweepGNN holdouts still improving at epoch 150, two scaling seeds stopped at epoch ~40 on
  noise, and 5/9 GCN holdouts stopped early. Everything that feeds a headline, holdout or scaling number was
  rerun under the budgets above, with the release model at the same budget as the holdout model so the
  holdout gap compares equal training. Configs: `sweepgnn_main_final`, `sweepgnn_down_final`,
  `gcn_main_final`, `sweep_sweepgnn_final` (holdout, scaling, kW-L1), `gcn_holdout_final`, `gcn_scale_final`.
- **Selection and scoring.** All choices were made on validation; test was scored once per final run with
  `solar_hc.learning.evaluate` (pooled over labeled buses, 95% CIs from a feeder-level bootstrap in each
  `results/*.json`). "±" in the tables is the sample std over 3 seeds.
- **Compute.** Apple M-series laptop CPU (3 runs × 3 threads) and one GCP c2d-standard-32 VM (CPU only).
  A 300-epoch SweepGNN run takes 1–2.5 h on 3 threads.

## Findings

1. **SweepGNN beats the tuned GCN, most clearly in relative accuracy and approval decisions.** Release test:
   MAE 11.2 ± 0.2 vs 12.5 ± 0.2 kW; mae_log 0.015 vs 0.059 (4× lower); 99.4% vs 92.7% of buses within 20%
   of the true HC; for a 50 kW request, false approvals 0.5% vs 2.3% and missed approvals 0.7% vs 3.3%.
   R² is the same (0.93). The MAE gap is small only because of the ≥1 MW tail (next point): below 1 MW,
   SweepGNN's error is 3–5× lower than GCN's in every HC range.
2. **The kW error is the ≥1 MW tail.** 646 test buses (0.6%) have true HC ≥ 1 MW. Their MAE is about
   1,000–1,600 kW for every model, and they make up about 10 of SweepGNN's 11 kW mean error. On those buses
   GCN (1,332 kW) is *better* than full SweepGNN (1,605 kW). Below 1 MW, SweepGNN's MAE is 0.4 kW (<50 kW),
   1.0 kW (50–200 kW) and 5 kW (200–1000 kW), against GCN's 1.5, 3.6 and 26 kW. Error is highest near the
   substation (depth ≤10) and in urban/industrial feeders, where the large-HC buses are. Report both MAE
   and mae_log: MAE is dominated by a few hundred buses, mae_log measures typical relative error.
3. **Ablations: the downward sweep carries the model.** All at 150 epochs / patience 20, 3 seeds each.
   - Up sweep only fails: test MAE 27 kW, mae_log 0.29. One seed diverged (non-finite gradients at epoch 8)
     and seed 3 replaced it. A bus's HC depends on its path to the substation, which only the downward
     sweep sees.
   - Down sweep only has *lower kW MAE* than the full model: test 8.4 vs 10.9 kW here, and 7.4 vs 11.2 kW
     (validation 11.1 vs 12.8 kW) at the headline budget. Its mae_log is slightly worse (0.018–0.021 vs
     0.015–0.017). The gain is on the largest-HC buses (≥1 MW: 1,013 vs 1,605 kW; 200–1000 kW: 4.1 vs
     5.1 kW). Below 200 kW, the full model is as good or better.
   - Edge features matter: without them, test MAE rises by 3.5 kW and mae_log by 4× (to GCN's level).
   - Mean vs sum aggregation, and hidden size 32/64/128, are within seed noise on test. Hidden 64 is best
     on validation; hidden 32 has one bad seed.
   - Loss: kW-L1 gives a similar kW MAE to log-L1 (10.0 vs 10.3 kW, seed 0) but 1.7× worse mae_log.
4. **Region holdout: SweepGNN generalizes to an unseen region better than GCN.** Paired comparison on the
   held-out region's release test feeders:
   - Training without the region costs SweepGNN +5.8 (AUS), +2.2 (GSO) and +2.6 (SFO) kW. It costs GCN
     +9.8, +2.1 and +6.2 kW.
   - Trained without the region, SweepGNN beats GCN trained without it in all three regions (AUS 20.8 vs
     26.1, GSO 9.3 vs 13.3, SFO 12.6 vs 16.5 kW).
   - It beats GCN trained *with* the region only on GSO.
   - On all of the held-out region's feeders: SweepGNN 15.7 / 18.9 / 12.8 kW, GCN 19.8 / 23.6 / 16.5 kW.
     The train median is 87–96 kW.
   - GSO's paired set is small (9 feeders), so its per-seed numbers vary.
5. **Data scaling: SweepGNN needs about half the data for the same error.** SweepGNN at 10% of the training
   feeders ≈ GCN at 25% (19.2 vs 19.0 kW); SweepGNN at 25% ≈ GCN at 50% (17.0 vs 17.5); SweepGNN at 50% is
   close to GCN at 100% (13.5 vs 12.5). Neither model has saturated at 100%. SweepGNN seeds vary more at 25%:
   one seed plateaus higher, even with patience 80.
   Down-sweep-only SweepGNN overfits at 10%: 24.0 kW, with validation error rising after epoch ~40 in all
   three seeds. From 25% up it is the best model (13.2 / 10.3 / 7.4 kW at 25 / 50 / 100%). Down-only at 25%
   already beats GCN at 100% in kW MAE.
6. **Down-sweep-only SweepGNN holds up under region holdout.**
   - It has the lowest kW MAE in every region: on all of the held-out region's feeders, 11.1 (AUS),
     18.4 (GSO) and 11.1 (SFO) kW.
   - Paired holdout gaps are +2.3, +3.4 and +3.0 kW.
   - Holdout and scaling runs: `configs/sweepgnn_down_holdout_scale.json`.

7. **SweepGNN is as fast as the LightGBM baseline: about 2,200× faster than the OpenDSS label search.**
   Same 200 random test graphs (seed 0; about 508 nodes and 86 labeled buses each) and the same protocol as
   the LightGBM timing in [nongraph_baselines.md](nongraph_baselines.md): Apple M5 laptop CPU, one graph at a
   time, 10 warm-up graphs. Times are the mean of two runs, which agreed within 3%.

   | model | load (ms) | prepare (ms) | predict (ms) | total with loading (ms) | speedup vs OpenDSS (11.92 s) |
   |---|---|---|---|---|---|
   | SweepGNN, 1 thread | 1.5 | 0.3 | 3.5 | 5.4 | ~2,200× |
   | SweepGNN, 4 threads | 1.6 | 0.4 | 7.2 | 9.2 | ~1,300× |
   | Down-only, 1 thread | 1.5 | 0.3 | 2.4 | 4.3 | ~2,800× |
   | LightGBM + tree features, 1 / 4 threads | 1.1 | 0.3 | 2.7 / 0.8 | 4.1 / 2.1 | ~2,900× / ~5,600× |

   - Batching the 200 graphs 32 at a time on 4 threads, with the graphs already in memory, takes 1.1 ms per
     graph for SweepGNN (~10,800×) and 0.6 ms for down-only (~21,000×).
   - On a single graph, 4 threads are *slower* than 1. The sweep runs one tree depth at a time (44 steps on average
     per graph), and each step is too small to split across threads.
   - Down-only is faster because it has one sweep instead of two (34k vs 54k parameters).
   - Check: the timed predictions match each run's `predictions.csv.gz` to within 0.05 kW.
   - The OpenDSS caveats from the LightGBM timing apply here too: its time was measured on the machine that
     built the corpus, and building a graph from a raw circuit is not counted.
   - Script: `scripts/time_sweepgnn.py`. Output: `docs/figures/data/timing_sweepgnn.json`. Figure:
     `docs/figures/fig5_speed.png`, rebuilt with `scripts/make_plots.py --speed-only`.

8. **All GNNs run in 3–10 ms per graph: 1,300–4,000× faster than OpenDSS.** All the GNNs in the report were
   timed in one process on the same 200 test graphs, with the protocol above (`scripts/time_gnns.py`). Two runs
   agreed within 3% one graph at a time and within 15% batched. The PyG baselines were timed with random weights
   at the reported architectures (hidden 64), because inference time does not depend on the weight values.

   | model | parameters | one graph, 1 thread, with loading (ms) | speedup | batch of 32, 4 threads, in memory (ms/graph) | speedup |
   |---|---|---|---|---|---|
   | GCN, 8 layers | 44k | 3.4 | ~3,500× | 1.0 | ~12,000× |
   | GraphSAGE, 8 layers | 76k | 3.0 | ~3,900× | 0.7–0.8 | ~15,000× |
   | GATv2, 16 layers | 216k | 9.4 | ~1,300× | 5.7 | ~2,100× |
   | GINE, 16 layers | 215k | 5.4 | ~2,200× | 2.6–2.7 | ~4,500× |
   | SweepGNN | 54k | 5.3 | ~2,200× | 1.0 | ~11,500× |
   | SweepGNN, down-only | 34k | 4.2 | ~2,800× | 0.5 | ~22,000× |
   | LightGBM + tree features (from above) | – | 4.1 | ~2,900× | – | – |

   - About 1.5 ms of each single-graph time is loading the file, the same for every model.
   - GATv2's attention makes it the slowest model.
   - With batching, SweepGNN is about as fast as GCN despite running one step per tree depth. It is 2.5×
     faster than GINE and 5.5× faster than GATv2, the two 16-layer models.
   - Output: `docs/figures/data/timing_gnns.json`. `docs/figures/fig5_speed.png` shows every model.

## Which SweepGNN to headline

Both SweepGNN variants beat GCN on every headline metric. The choice between them depends on the metric.

- **Down-sweep only** has the lowest kW MAE everywhere except at 10% data, and the lowest validation MAE,
  which is the selection metric used throughout. Its gain is on the largest-HC buses.
- **Full SweepGNN** (both sweeps) has the best mae_log and the most consistent seeds, and is better at
  10% data.

Recommended framing:

- present the full model as the architecture;
- present "the downward sweep alone is enough, and better in kW" as the main ablation finding;
- report both in the headline table, with both MAE and mae_log.

## Run inventory

| What | Config | Runs | Where the results are |
|---|---|---|---|
| SweepGNN headline | `configs/sweepgnn_main_final.json` | 3 seeds | `runs/release/sweepgnn_main_final`, `results/sweepgnn__seed*__test__2026121*.json` |
| SweepGNN down-only (300/40) | `configs/sweepgnn_down_final.json`; holdout + scaling in `configs/sweepgnn_down_holdout_scale.json` | 3; 18 | `results/sweepgnn-down-only-e300__*` |
| GCN headline | `configs/gcn_main_final.json` | 3 | `results/gcn-l8-admit-log__seed*__test__*` |
| Ablations (150/20) | `configs/sweep_sweepgnn.json`, `ablation_seeds{,2,3}_sweepgnn.json` | 3 per variant | `results/sweepgnn-{down-only,up-only,no-edges,mean-agg,h32,h128}__*` |
| kW-L1 loss | `configs/sweep_sweepgnn_final.json` (`main_l1_s0`) | 1 | `results/sweepgnn-l1__*` |
| Holdout | `configs/sweep_sweepgnn_final.json`, `configs/gcn_holdout_final.json` | 3 regions × 3 seeds each | `results/*__holdout_<R>*` |
| Scaling | `configs/sweep_sweepgnn_final.json`, `configs/gcn_scale_final.json` | 3 fractions × 3 seeds each | `results/*trainedon_scale_*` |

`results/` also keeps the records of the first (150-epoch, patience-20) release runs. Every record names the
predictions file it scored, so `scripts/report_tables.py` selects runs by path; `evaluate table` uses the
latest scoring per model and seed, which is the final run. The ablation reference row uses the 150/20
SweepGNN main runs on purpose (same budget as the ablations).

## Reproduce

```sh
.venv/bin/python scripts/sweep.py configs/sweepgnn_main_final.json --workers 3 --threads 3
.venv/bin/python -m solar_hc.learning.evaluate score runs/release/sweepgnn_main_final/main_s0/predictions.csv.gz \
    --model sweepgnn --seed 0 --split test
# holdout: all feeders of R, then paired (holdout model; release model with --trained-on release)
.venv/bin/python -m solar_hc.learning.evaluate --splits configs/splits/holdout_GSO.json score ... --split test
.venv/bin/python -m solar_hc.learning.evaluate --splits configs/splits/holdout_GSO_paired.json score ... --split test
python3 scripts/report_tables.py > docs/results_tables.md
```
