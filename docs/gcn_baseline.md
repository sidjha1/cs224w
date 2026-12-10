# GCN baseline: tuning log and error analysis

Dataset: release `training-corpus-2026-12-09` (392 feeders, 7,334 graphs, 625,160
labeled buses; scorer dataset id `c27159dbfbae`). All tuning used the **validation
split** (59 feeders, 100,674 buses). Test has been scored only for the first
untuned run (below). Every number here can be reproduced from the commands at the end.

## Setup shared by all runs

- Model: `solar_hc.learning.pyg.MPNN(kind="gcn")`. A 2-layer MLP encoder (15 node
  features → 64), then *L* GCN message-passing layers (each: `GCNConv` → SiLU →
  residual → LayerNorm), then a 2-layer readout with a softplus kW head (`100 · softplus`).
  *L* layers means *L* hops of receptive field. GCN ignores the 59 edge features,
  except for the optional scalar admittance edge weight.
- Training (`solar_hc.learning.train_pyg`): AdamW, lr 1e-3, batch 32 graphs, gradient
  clip 1.0, early stopping on val MAE (patience 20, max 150 epochs), best-val checkpoint.
  CPU, 3 threads per run, 3 runs in parallel on a 10-core M-series Mac.
- Features standardized with train-split statistics only.

## Sweep (`configs/sweep_gcn.json`, `scripts/sweep.py`)

One factor changed at a time from the anchor *4 layers, hidden 64, dropout 0,
weight decay 1e-4, no LR schedule, L1 loss in kW*. The first six runs used an earlier
anchor (dropout 0.1, weight decay 1e-3, plateau schedule). That anchor turned out
worse, so the sweep was restarted around the better one. Each run's full settings are
in `runs/release/sweep_gcn/summary.md`.

Validation results, sorted by MAE (lower is better; "≥20" excludes feeders with fewer than 20 buses):

| run | change from anchor | MAE kW | MAE ≥20 | mae_log | within 20% | RMSE kW | false appr. 50 kW | missed appr. 50 kW | min |
|---|---|---|---|---|---|---|---|---|---|
| admit_l8 | admittance edge weights, 8 layers | **17.07** | 17.09 | 0.099 | **0.874** | 193 | **0.9%** | 7.2% | 33 |
| ref_seed1 | anchor, seed 1 | 17.52 | 17.54 | 0.108 | 0.836 | 199 | 2.4% | 9.5% | 40 |
| loss_log_l1 | L1 on log1p(kW) | 17.82 | 17.84 | 0.104 | 0.855 | 189 | 2.0% | 8.8% | 25 |
| depth_l16 | 16 layers | 17.91 | 17.93 | **0.099** | 0.856 | 205 | 3.8% | **3.9%** | 73 |
| reg_ref (anchor) | — (seed 0) | 18.33 | 18.35 | 0.122 | 0.811 | 204 | 1.3% | 12.4% | 28 |
| depth_l8 | 8 layers | 18.34 | 18.36 | 0.119 | 0.821 | 203 | 1.4% | 11.3% | 39 |
| admit_l4 | admittance edge weights | 18.88 | 18.90 | 0.122 | 0.813 | 199 | 1.5% | 9.4% | 27 |
| reg_d0_wd1e-4 | plateau LR schedule | 20.26 | 20.29 | 0.151 | 0.736 | 210 | 1.9% | 13.3% | 24 |
| reg_d0_wd1e-2 | weight decay 1e-2 + plateau | 20.89 | 20.91 | 0.167 | 0.705 | 211 | 1.3% | 19.1% | 22 |
| depth_l2 | 2 layers | 21.51 | 21.53 | 0.185 | 0.690 | 207 | 2.3% | 20.5% | 11 |
| loss_huber | Huber (δ = 100 kW) | 21.53 | 21.54 | 0.194 | 0.644 | 205 | 1.9% | 17.7% | 25 |
| reg_d0.1_wd1e-4 | dropout 0.1 + plateau | 21.87 | 21.89 | 0.177 | 0.692 | 216 | 2.0% | 20.0% | 21 |
| reg_d0.1_wd1e-3 | dropout 0.1, wd 1e-3 + plateau | 22.20 | 22.23 | 0.194 | 0.670 | 213 | 1.3% | 21.5% | 17 |
| reg_d0.2_wd1e-4 | dropout 0.2 + plateau | 22.64 | 22.67 | 0.193 | 0.672 | 215 | 1.9% | 21.1% | 20 |

### What we learned

- **Seed noise is about 0.8 kW MAE and 0.014 mae_log** (anchor seed 0 vs seed 1). With only
  one seed for most runs, treat differences under about 1 kW as ties.
- **Clearly worse** (3–5 kW, well beyond noise): dropout (it gets worse as dropout rises), the
  plateau LR schedule, weight decay 1e-2, Huber loss, and only 2 layers. The train–val gap
  (train MAE about 7 kW, val about 18 kW) is *not* fixed by dropout. It looks like
  generalization to unseen feeder layouts, not memorization.
- **Depth:** going from 2 to 4 layers helps a lot (21.5 → about 18 kW). Beyond 4, MAE flattens,
  while mae_log and missed approvals keep improving (16 layers: mae_log 0.099,
  missed approvals 3.9%) at 2–3× the cost.
- **Admittance edge weights** (`1/(1+|z|/z_ref)`, with z_ref = 0.0107 Ω, the median train line
  impedance) do nothing at 4 layers but give the best single run at 8 layers. One caveat:
  transformers and switches have no line impedance matrix, so they get weight 1.
- **Log-scale loss** ties on kW MAE and gives slightly better mae_log, both within noise.

## Error analysis: where the error comes from

**Small feeders are not the problem.** Feeders with fewer than 20 buses are 7 of 59 val
feeders and 7 of 59 test feeders. Their error per bus is huge (about 95 kW MAE), but they hold
only 0.19% (val) / 0.17% (test) of labeled buses. Excluding them changes every metric by less
than 0.2% (table above; test 16.17 → 16.04 kW for the first GCN).

**The error is concentrated in buses with very large hosting capacity:**

| label range | share of buses (val / test) | share of total abs. error (val / test) | MAE kW (val / test) | median relative error (val / test) |
|---|---|---|---|---|
| < 50 kW | 70% / 67% | 10% / 16% | 2.5 / 4.0 | 2.3% / 6.6% |
| 50–200 kW | 22% / 25% | 7% / 11% | 5.7 / 7.3 | 2.8% / 5.4% |
| 200–1000 kW | 6.7% / 7.6% | 10% / 15% | 26 / 33 | 3.1% / 5.0% |
| ≥ 1 MW | **0.8% / 0.6%** | **72% / 57%** | 1474 / 1434 | 14.6% / 14.8% |

(val: admit_l8; test: first GCN `gcn_l4_h64_s0`.) The worst 1% of buses, with a median label
of about 6.6 MW, carry 60–74% of all absolute error. The top-5 feeders carry about 40%; they are
mostly GSO industrial and large urban feeders. So kW MAE and RMSE mostly measure the ≥ 1 MW
tail. Report `mae_log`, the fraction within 20%, and the `label_bin_kw` breakdown next to MAE.
For the buses most relevant to rooftop PV requests (< 200 kW, 92% of buses), GCN errors are
about 3–7 kW, a median of 2–7% relative error.

## Seed confirmation (`configs/seeds_gcn.json`, validation, 3 seeds each)

| setting | val MAE kW (seeds) | mean ± sd | mae_log mean | within 20% | min/run |
|---|---|---|---|---|---|
| **8 layers + admittance + log_l1** | 15.83, 16.04, 16.52 | **16.13 ± 0.35** | **0.070** | 0.91 | 56–61 |
| 8 layers + admittance, L1 in kW | 17.07, 18.36, 17.63 | 17.69 ± 0.65 | 0.105 | 0.86 | 33–39 |
| 4 layers anchor, L1 in kW | 18.33, 17.52, 19.97 | 18.61 ± 1.25 | 0.117 | 0.82 | 28–40 |

Log-scale loss together with 8 admittance-weighted layers is clearly best: about 1.6 kW better MAE than the next
setting (more than 2× the seed sd) and about 35% better mae_log. Neither change alone was conclusive in the
single-seed sweep. The combination is the **final GCN baseline, `gcn-l8-admit-log`**.

## Test results

| model | seeds | test MAE kW | RMSE kW | mae_log | within 20% | R² | false appr. 20 / 50 kW | missed appr. 50 kW |
|---|---|---|---|---|---|---|---|---|
| train-median | 1 | 95.1 [56.7, 140] | 627 | 0.668 | 0.374 | ≈0 | – | – |
| gcn-l4 (untuned, seed 0) | 1 | 16.2 [10.7, 22.6] | 149 | 0.145 | 0.765 | 0.94 | 10.1% / 3.1% | 13.2% |
| **gcn-l8-admit-log (final)** | 3 | **13.05 ± 0.70** | 158 ± 6 | **0.068 ± 0.005** | **0.917 ± 0.008** | 0.935 | 3.8% / 2.6% | 4.1% |

(± is the sd over seeds; brackets are the 95% feeder-bootstrap CI for single runs.) Final-GCN test MAE by
label range: <50 kW 1.7, 50–200 kW 3.9, 200–1000 kW 28.9, ≥1 MW 1357 kW. By environment: rural 2.4,
urban 19.4, industrial 26.4. By region: AUS 17.1, GSO 10.8, SFO 11.1. The log loss trades slightly higher
RMSE (driven by the ≥1 MW tail) for much better relative accuracy and fewer false and missed approvals.

## Final runs at the longer budget, region holdout, data scaling

The final configuration was retrained at the budget used for every final model, max 300 epochs and patience
40 (`configs/gcn_main_final.json`). Test MAE is **12.5 ± 0.2 kW**, mae_log 0.059 ± 0.010, within 20% 0.927
(3 seeds). That is the headline GCN number; the 150-epoch, patience-20 runs above gave 13.05 ± 0.70. Region holdout
(`configs/gcn_holdout_final.json`) and data scaling (`configs/gcn_scale_final.json`, patience 80) use the same
protocol as SweepGNN. Results and the comparison with SweepGNN are in
[sweepgnn_results.md](sweepgnn_results.md) and [results_tables.md](results_tables.md).
The first overnight holdout and scaling runs (`overnight_gcn*`, patience 20/40) are superseded.

## Reproduce

```sh
# one run
.venv/bin/python -m solar_hc.learning.train_pyg --model gcn --layers 8 --edge-weight admittance --seed 0
# the whole sweep (resumable; finished runs are skipped; writes runs/release/sweep_gcn/summary.md)
.venv/bin/python scripts/sweep.py configs/sweep_gcn.json --workers 3 --threads 3
# score on val while tuning (not recorded); add --min-nodes 20 to drop tiny feeders
.venv/bin/python -m solar_hc.learning.evaluate score runs/release/sweep_gcn/admit_l8/predictions.csv.gz --model gcn --split val --no-record
```
