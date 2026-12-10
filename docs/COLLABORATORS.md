# Collaborator guide: baselines for the final report

Everything needed to train a model on the frozen dataset and report it so results are
comparable across the three of us. Code is on branch `training-corpus`.

## 1. Setup (about 10 minutes)

```sh
git clone https://github.com/sidjha1/cs224w.git && cd cs224w
git checkout training-corpus
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest -q          # all tests should pass
```

## 2. Get the dataset (the only dataset we use)

Release `training-corpus-2026-12-09`: 392 feeders, 7,334 graphs, 625,160 labeled buses,
feeder-level train/val/test split (274 / 59 / 59 feeders). It is 283 MB zipped and 2.1 GB unzipped.

```sh
mkdir -p data && cd data
curl -LO https://github.com/sidjha1/cs224w/releases/download/training-corpus-2026-12-09/training-corpus-2026-12-09.zip
shasum -a 256 training-corpus-2026-12-09.zip
# must print 4cbc9da2df3eabf41214037dad75ccebb113fb2b4e4bc3ccd4e194c650c81283
unzip -q training-corpus-2026-12-09.zip && rm training-corpus-2026-12-09.zip
cd ..
```

It must end up at `data/training-corpus-2026-12-09/` (gitignored). The scorer finds it
there automatically; override with `SOLAR_HC_DATASET=/path`. Don't use any other
copy of the data, older local runs or a re-split: scores are only comparable on this split.
The scorer prints dataset id `c27159dbfbae`. If yours differs, you have different data.

Each graph is one feeder at one operating point (season × hour × scenario). Labels are
hosting capacity in kW on buses with `label_mask = True`. The splits are by physical
feeder, so a feeder's snapshots are never split across train and test.

## 3. Train a model, then score it

Any model works if it writes `predictions.csv.gz` (`sample,node,y_pred,y_true`) for
every labeled bus. See README → "Shared evaluation" for the format and helpers.

```sh
# PyG baselines (gcn | sage | gatv2 | gine); about 10–40 min on a laptop CPU
.venv/bin/python -m solar_hc.learning.train_pyg --model gine --layers 4 --seed 0
# SweepGNN (writes predictions.csv.gz automatically)
.venv/bin/python -m solar_hc.learning.train --config data/training-corpus-2026-12-09/training_config.json --output-dir runs/release/sweepgnn_s0

# while tuning: validation only, nothing recorded
.venv/bin/python -m solar_hc.learning.evaluate score runs/release/gine_l4_h64_s0/predictions.csv.gz --model gine-l4 --split val --no-record
# final config only: test, once per seed; writes results/<model>__seed<k>__test__<time>.json
.venv/bin/python -m solar_hc.learning.evaluate score runs/release/gine_l4_h64_s0/predictions.csv.gz --model gine-l4 --seed 0
.venv/bin/python -m solar_hc.learning.evaluate table                     # everyone's results
.venv/bin/python -m solar_hc.learning.evaluate compare A.csv.gz B.csv.gz # is A really better than B?
```

Commit and push the small `results/*.json` files (one per run, so no merge conflicts).
`runs/` (checkpoints, predictions) stays local.

Laptop notes: on an M-series Mac, CPU is as fast as MPS, so the default `--device cpu` is fine. Each
run uses about 3 GB of RAM. Three runs in parallel with `--threads 3` work on a 10-core, 16 GB Mac.
`scripts/sweep.py configs/<sweep>.json` runs a list of configurations in parallel and ranks them
on val (see `configs/sweep_gcn.json`).

## 4. Ground rules

1. **Tune on val, score test once** per final (model, seed). Don't pick settings by test score.
2. **3 seeds** per reported model. Seed-to-seed noise is about 0.8 kW MAE, so a difference under
   about 1 kW is a tie unless `evaluate compare` says otherwise (it resamples feeders, paired).
3. **Same objective by default**: MAE in kW on labeled buses. Other losses (`--loss log_l1`)
   are fine as a tuned option, but say so in `--notes`.
4. **Consider `--loss log_l1`.** It was the biggest single improvement for GCN (val MAE 17.7 → 16.1 kW,
   mae_log 0.105 → 0.070); SweepGNN uses it too. Tune it like any other option, on val.
5. **Report more than kW MAE.** Buses ≥ 1 MW are under 1% of buses but carry 57–72% of the kW error.
   Report `mae_log`, `within_20pct` and false/missed approvals at 20 and 50 kW, plus the
   `label_bin_kw` breakdown. Details in [gcn_baseline.md](gcn_baseline.md).
6. Name models descriptively (`gine-l4`, `gcn-l8-admit`) and record settings in `--notes`.
7. **Every reported model also gets a region holdout** (section 4a). Use the same final settings,
   retrained 3 times, once with each region held out (at least 1 seed each, 3 if time allows).

## 4a. Region holdout (required for every baseline)

Does the model generalize to a region it has never seen? Split files live in `configs/splits/`
(regenerate with `python3 scripts/make_region_splits.py`):

| file | train | val | test |
|---|---|---|---|
| `holdout_<R>.json` (train with this) | release train feeders outside R | release val feeders outside R | **all** feeders of R (AUS 127, GSO 61, SFO 204) |
| `holdout_<R>_paired.json` (scoring only) | same | same | only R's release test feeders (AUS 19, GSO 9, SFO 31) |

The held-out region is never used for training or model selection. Release test feeders of the other two
regions are `unused`, so train and val are exactly the release train and val minus region R.

```sh
# train with R held out (PyG baselines; SweepGNN: add --split-file to solar_hc.learning.train)
.venv/bin/python -m solar_hc.learning.train_pyg --model gine --layers 4 --seed 0 --splits configs/splits/holdout_GSO.json
# main holdout number: all GSO feeders
.venv/bin/python -m solar_hc.learning.evaluate --splits configs/splits/holdout_GSO.json score runs/release/gine_l4_h64_holdout_GSO_s0/predictions.csv.gz --model gine-l4 --seed 0
# paired gap on identical feeders: the holdout model and your normal (release) model, both on GSO's release test feeders
.venv/bin/python -m solar_hc.learning.evaluate --splits configs/splits/holdout_GSO_paired.json score runs/release/gine_l4_h64_holdout_GSO_s0/predictions.csv.gz --model gine-l4 --seed 0
.venv/bin/python -m solar_hc.learning.evaluate --splits configs/splits/holdout_GSO_paired.json score runs/release/gine_l4_h64_s0/predictions.csv.gz --model gine-l4 --seed 0 --trained-on release
.venv/bin/python -m solar_hc.learning.evaluate --splits configs/splits/holdout_GSO_paired.json table
# non-torch baselines: fit on the holdout train set, e.g.
.venv/bin/python -m solar_hc.learning.baselines median --splits configs/splits/holdout_GSO.json --out runs/release/holdout/median_holdout_GSO/predictions.csv.gz
```

Run all three regions (AUS, GSO, SFO). Holdout results are recorded and tabled separately (columns
"scored on" and "trained on"), so they never mix with the main results. Caveats for the write-up:
- Holdout models train on fewer feeders: 185 (AUS held out), 231 (GSO) or 132 (SFO), against 274 normally.
  Part of the gap is data size, not region shift.
- All industrial feeders are in GSO, so holding out GSO also holds out the industrial environment.
- GSO's paired set is only 9 feeders, so treat its CI as wide. The all-feeder file (61) is the main number.

Reference (train-median, test MAE in kW): holdout AUS 94.6, GSO 95.6, SFO 86.6 (all feeders of R).

## 4b. Data scaling

Does more training data help? `configs/splits/scale_{10,25,50}.json` keep the release val and test sets
and train on 10/25/50% of the release train feeders (29/70/138 of 274). The subsets are stratified by region and nested
(10 ⊂ 25 ⊂ 50), and identical on every machine (regenerate with `python3 scripts/make_scaling_splits.py`).
100% is the normal run.

```sh
.venv/bin/python -m solar_hc.learning.train_pyg --model gine --layers 4 --seed 0 --splits configs/splits/scale_25.json
# test is the release test set, so score WITHOUT --splits and tag what it was trained on:
.venv/bin/python -m solar_hc.learning.evaluate score runs/release/gine_l4_h64_scale_25_s0/predictions.csv.gz --model gine-l4 --seed 0 --trained-on scale_25
.venv/bin/python -m solar_hc.learning.evaluate table   # scale runs appear as separate "trained on" rows
```

Data scaling is required for SweepGNN (already in `configs/sweep_sweepgnn.json`) and optional for the other
baselines. The best use of it is one strong baseline next to SweepGNN, to see which uses data better.

## 5. Who does what

| Person | Owns | Status |
|---|---|---|
| Evan | Shared scorer, PyG code, **GCN baseline**, and **SweepGNN** (the proposed model): main runs, ablations, region holdout, data scaling | **Done.** Release test MAE: SweepGNN 11.2 ± 0.2 kW (mae_log 0.015), down-sweep-only SweepGNN 7.4 ± 0.5, GCN 12.5 ± 0.2 (mae_log 0.059); all ablations with 3 seeds; holdout and scaling for GCN and SweepGNN (3 seeds each). Write-up: [sweepgnn_results.md](sweepgnn_results.md); all numbers: [results_tables.md](results_tables.md) (regenerate with `python3 scripts/report_tables.py > docs/results_tables.md`). |
| A | **Non-graph baselines**: MLP on node features; LightGBM on node features plus tree-path features (cumulative r/x to the substation, depth, downstream load). The train-median reference is in `solar_hc/learning/baselines.py` as a template. Also the **speed comparison**: inference time vs OpenDSS `search_seconds` in `dataset_manifest.json`. | not started (`pip install lightgbm`) |
| B | **GNN baselines**: GraphSAGE, GATv2, GINE with `train_pyg`. Start from the GCN findings: no dropout, weight decay 1e-4, no LR schedule, 4–8 layers. Then a layer sweep (2/4/8/16) for the error-vs-depth plot. | not started |
| All | **Region holdout of your own models** (section 4a). Plots: error vs depth and feeder size, per-region and per-environment breakdowns; write-up | — |

The two collaborators decide between them who takes A and who takes B. Report progress by pushing `results/*.json`, and
add a short note to `docs/` for anything beyond a plain run, as `docs/gcn_baseline.md` does.

## 6. Where everything else is documented

| Topic | Location |
|---|---|
| How the dataset was generated (SMART-DS → OpenDSS → labels), resuming a corpus run | README → "Training corpus", "Pilot definition", "Outputs" |
| SweepGNN model and trainer | README → "SweepGNN" |
| PyG converter, `train_pyg` options, sweeps | README → "PyG baselines" |
| Scorer, prediction format, metrics, `--min-nodes`, breakdowns | README → "Shared evaluation" |
| GCN tuning results and error analysis | [docs/gcn_baseline.md](gcn_baseline.md) |
| SweepGNN vs GCN: final results, ablations, holdout, scaling | [docs/sweepgnn_results.md](sweepgnn_results.md), tables in [docs/results_tables.md](results_tables.md) |
| Dataset release (download, checksum, attribution) | GitHub release `training-corpus-2026-12-09` |
