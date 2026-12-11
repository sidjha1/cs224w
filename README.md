# CS224W: predicting solar hosting capacity on distribution feeders with GNNs

> **Collaborators: start with [docs/COLLABORATORS.md](docs/COLLABORATORS.md).** It covers setup,
> downloading the frozen dataset, training and scoring a baseline, the ground rules, and who does what.

## The problem, and why a graph model

A utility must decide whether a customer can connect new rooftop solar. The quantity it needs is the
**hosting capacity (HC)** of the customer's meter: the largest new PV output (AC kW) that bus can inject
before any bus voltage leaves the [0.95, 1.05] pu band or any line/transformer exceeds its normal current
rating. Today this is answered with a power-flow simulation per request. We generate those answers with
OpenDSS on the public SMART-DS feeders (one label per customer bus, found by a bracketed search over kW)
and train models that predict HC for every bus of a feeder in milliseconds.

The input is naturally a graph. A distribution feeder is a **rooted tree**: buses are nodes, and lines,
transformers and regulators are edges carrying impedance (ohms) and ratings, with the substation as the root.
A bus's HC depends on the whole electrical path back to the substation (voltage rise accumulates along it)
and on the load and existing PV in the surrounding subtree. A per-bus tabular model cannot see either. GNNs
can, and the tree shape suggests a specific architecture, **SweepGNN**, which copies the
backward/forward sweep used by radial power-flow solvers: one message pass from the leaves up to the
substation, then one from the substation down to the leaves, so every bus sees its whole subtree and
its whole path to the root regardless of depth (test feeders are about 44 levels deep on average).

## Where the GNN code lives (PyTorch Geometric)

All models live in [`src/solar_hc/learning/`](src/solar_hc/learning/):

| File | What it contains |
|---|---|
| [`pyg.py`](src/solar_hc/learning/pyg.py) | `to_pyg`: feeder tree -> PyG `Data` (both edge directions, standardized features, optional admittance edge weight). `MPNN`: GCN / GraphSAGE / GATv2 / GINE baselines from `GCNConv`, `SAGEConv`, `GATv2Conv`, `GINEConv`, with a shared encoder, residual + LayerNorm blocks and a softplus kW head. |
| [`sweep_pyg.py`](src/solar_hc/learning/sweep_pyg.py) | **SweepGNN as PyG `MessagePassing`**: `SweepConv` (message `psi([h_src, e])`, sum/mean aggregation), `level_schedule` (groups nodes by depth, edges by level pair) and `PyGSweepGNN` (upward then downward sweep, one `SweepConv` call per depth). See [SweepGNN in PyG](#sweepgnn-in-pyg-messagepassing). |
| [`model.py`](src/solar_hc/learning/model.py) | The original SweepGNN in plain PyTorch on a `TreeBatch` (same equations and parameters; checkpoints load into either). The reported numbers were produced with this file. |
| [`data.py`](src/solar_hc/learning/data.py) | Loading and validating `graph.pt` exports, feeder-level splits, train-only feature statistics, `TreeBatch` collation with per-depth schedules. |
| [`train.py`](src/solar_hc/learning/train.py), [`train_pyg.py`](src/solar_hc/learning/train_pyg.py) | Training loops for SweepGNN and the PyG baselines (masked loss on labeled buses, AdamW, gradient clipping, early stopping on validation MAE). |
| [`evaluate.py`](src/solar_hc/learning/evaluate.py) | The single scorer every model goes through: shared `predictions.csv.gz` format, pooled metrics, approval error rates, feeder-level bootstrap CIs, breakdowns. |
| [`baselines.py`](src/solar_hc/learning/baselines.py), [`lgbm_baseline.py`](src/solar_hc/learning/lgbm_baseline.py), [`lgbm_prepare.py`](src/solar_hc/learning/lgbm_prepare.py) | Non-graph references: train median, depth median, LightGBM with hand-built tree-path features. |

SweepGNN, per node `v` with features `x_v` and edge features `e`:

    upward   (leaves -> root):  u_v  = phi_up([x_v, SUM_{c in children(v)} psi_up([u_c, e_cv])])
    downward (root -> leaves):  d_v  = phi_down([u_v, psi_down([d_parent(v), e_parent(v),v])])
    readout:                    HC_v = 100 kW * softplus(readout([u_v, d_v]))

In PyG, a standard layer updates all nodes at once, so L layers see L hops. `PyGSweepGNN` instead calls
`SweepConv.propagate` once per tree depth on the bipartite edge set between two adjacent levels, deepest
level first for the upward sweep and root first for the downward sweep, so each node is updated only
after its children (or its parent) are final. Edge direction is read from node depth, so it works on an
ordinary PyG `Batch`. `tests/test_sweep_pyg.py` checks that it matches `model.py` exactly (outputs and
gradients, every ablation, and the trained checkpoints).

## Results at a glance

Release test set (59 held-out feeders, about 100k labeled buses), mean over 3 seeds. `mae_log` is the mean
|log1p(pred) - log1p(true)|, i.e. typical relative error. Numbers are copied from the linked docs;
every value there is generated from the committed `results/*.json` by `scripts/report_tables.py`.

| Model | Test MAE (kW) | mae_log | Source |
|---|---:|---:|---|
| Train median (constant) | 95.1 | 0.668 | [results_tables.md](docs/results_tables.md) |
| LightGBM, node features only | 25.3 | 0.286 | [nongraph_baselines.md](docs/nongraph_baselines.md) |
| LightGBM + hand-built tree-path features | 9.02 | 0.056 | [nongraph_baselines.md](docs/nongraph_baselines.md) |
| GCN, 8 layers (admittance edge weights) | 12.5 | 0.059 | [results_tables.md](docs/results_tables.md) |
| GraphSAGE, 8 layers, log-L1 | 12.90 | 0.0570 | [Final baseline experiments](docs/gnn_baselines.md) |
| GATv2, 16 layers, log-L1 | 10.76 | 0.0190 | [Final baseline experiments](docs/gnn_baselines.md) |
| GINE, 8 layers, log-L1 | 10.17 | 0.0216 | [Final baseline experiments](docs/gnn_baselines.md) |
| **SweepGNN** | 11.2 | **0.015** | [results_tables.md](docs/results_tables.md) |
| **SweepGNN, down sweep only** | **7.4** | 0.018 | [results_tables.md](docs/results_tables.md) |

Mean kW error is dominated by the 0.6% of buses with HC >= 1 MW; below 1 MW SweepGNN's MAE is 3-5x lower than
GCN's in every HC range. Ablations, region holdouts, data scaling, inference timing (all GNNs run in
3-10 ms per graph, versus about 12 s for the OpenDSS label search) and the physics probe are discussed in
[docs/sweepgnn_results.md](docs/sweepgnn_results.md), [docs/gnn_baselines.md](docs/gnn_baselines.md),
[docs/gcn_baseline.md](docs/gcn_baseline.md) and [docs/sweepgnn_physics.md](docs/sweepgnn_physics.md).

## Repository layout

```
src/solar_hc/
  learning/          models, training and evaluation (see the table above)
  source.py          download a feeder's OpenDSS files from the SMART-DS bucket (checksummed)
  simulator.py       OpenDSS wrapper: baseline snapshot selection, voltage/thermal feasibility checks
  pv.py              existing customer PV: native output at the snapshot, then frozen P/Q
  graph.py           extract the rooted bus tree (nodes, edges with impedance/ratings)
  search.py          hosting-capacity search for one bus (doubling, audit, bisection)
  pipeline.py        single-feeder prepare -> label -> export, with resumable checkpoints
  export.py          graph + labels -> PyG Data saved as graph.pt (+ feature_schema.json)
  validation.py      independent fresh-engine re-check of saved labels
  cli.py, common.py  `solar-hc` command and shared helpers
  corpus/            multi-feeder corpus builder (feeder selection, snapshots, scenarios, compaction)
  batch/             small sequential multi-feeder experiment runner
scripts/             training sweeps, bootstrap tests, timing, tables and figures (each has a usage docstring)
configs/             pipeline configs, training/sweep configs, split files (configs/splits/)
tests/               pytest suite (pipeline, search, graph extraction, PyG models, SweepGNN equivalence, scorer)
docs/                results write-ups, generated tables and figures
results/             committed per-run test scores (JSON) read by the table and figure scripts
```

## Quick start: install, train, evaluate, reproduce

```sh
python3 -m venv .venv && .venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest -q
```

Get the frozen dataset (`data/training-corpus-2026-12-09/`, 392 feeders, 7,334 graphs, 625,160 labeled
buses; download command and checksum in [docs/COLLABORATORS.md](docs/COLLABORATORS.md) §2). Then:

```sh
# SweepGNN, one seed (writes runs/.../predictions.csv.gz); the headline runs use log-L1, 300 epochs, patience 40
.venv/bin/python -m solar_hc.learning.train --config data/training-corpus-2026-12-09/training_config.json \
  --output-dir runs/release/sweepgnn_s0 --set batch_size=32 --set device=cpu --set loss=log_l1 \
  --set epochs=300 --set patience=40 --set seed=0
# a PyG baseline
.venv/bin/python -m solar_hc.learning.train_pyg --model gcn --layers 8 --edge-weight admittance --loss log_l1 --seed 0
# score on test (writes results/<model>__seed<k>__test__<time>.json); compare two models with a paired feeder bootstrap
.venv/bin/python -m solar_hc.learning.evaluate score runs/release/sweepgnn_s0/predictions.csv.gz --model sweepgnn --seed 0
.venv/bin/python -m solar_hc.learning.evaluate compare A/predictions.csv.gz B/predictions.csv.gz
```

The exact headline configurations (3 seeds each) are `configs/sweepgnn_main_final.json`,
`configs/sweepgnn_down_final.json` and `configs/gcn_main_final.json`, run with
`scripts/sweep.py <config> --workers 3 --threads 3`. Tables are regenerated with
`python3 scripts/report_tables.py > docs/results_tables.md` and figures with `scripts/make_plots.py`,
`scripts/plot_core_results.py` and `scripts/plot_heldout_results.py` (see the reproduction sections at the end).
Regenerating the dataset itself (`solar_hc.corpus.run`) takes many CPU-hours of OpenDSS solves and is
described under [Training corpus](#training-corpus-deadline-bound-resumable).

The remaining sections document each part in detail, starting with the data pipeline.

---

## Data pipeline: single-feeder pilot (run locally on macOS)

An end-to-end pilot for **independent PV additions** at customer buses on one
SMART-DS SFO feeder. It downloads source files, selects a load snapshot, extracts
a rooted graph, calculates hosting-capacity labels with OpenDSS, and exports
PyTorch Geometric tensors. The multi-feeder corpus below reuses the same modules.


The pilot was exercised on Apple Silicon with Python 3.10. OpenDSSDirect bundles
the DSS-Extensions engine; a separate Windows OpenDSS installation is unnecessary.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/solar-hc run
```

The environment is already installed in this checkout. The source download is
about **36 MB**, plus Python dependencies. Raw data and generated outputs are
ignored by Git. `requirements-macos-arm64.lock` records the tested environment;
to reproduce its dependency versions, install it before installing this package.

For a short first run or to resume labeling:

```sh
.venv/bin/solar-hc run --max-buses 2
.venv/bin/solar-hc label
```

`--max-buses` limits the number of **additional** buses processed in that command.
Each completed bus is checkpointed atomically. Repeating `run` verifies cached
source checksums and reuses the prepared snapshot and completed labels.

Individual stages are also available:

```sh
.venv/bin/solar-hc download
.venv/bin/solar-hc prepare
.venv/bin/solar-hc label
.venv/bin/solar-hc validate
.venv/bin/python -m pytest -q
```

Settings live in `configs/sfo_pilot.json`. Changing source, settings, pipeline code,
or dependency versions invalidates checkpoint reuse. Use a new `data_dir` in a
copied config for a new experiment, then pass `--config path/to/config.json`.
Relative data paths resolve from the config directory's parent.

## Pilot definition

- **Source:** SMART-DS v1.0 / 2016 / SFO / P1U / `base_timeseries`, feeder
  `p1uhs0_1247--p1udt942`. Source files remain unchanged. Only referenced DSS files
  and annual CSV profiles are downloaded from the public OEDI bucket.
- **Graph:** 84 buses, 83 physical components, maximum depth 17, and 26 customer
  buses eligible for labels. The root is the feeder-head voltage source, which
  substitutes for the upstream substation in this standalone feeder model.
- **Snapshot:** rank coincident 15-minute samples between 11:00 and 14:00 model
  time by total real demand; choose the lowest-load baseline-feasible sample.
  Rejected samples are retained in `baseline_audit.json`. Profiles use model time;
  no geographic timezone, weather guarantee, or leap-day correction is inferred.
- **PV:** this source scenario has **zero existing PV**. New PV delivers its
  tested AC kW at unity power factor. Capacity is AC injection, not DC panel
  nameplate. Each bus is tested independently with all other buses at baseline.
- **Connections:** injection follows the customer's source voltage, connection
  type and phase terminals. Total bus injection is divided equally among distinct
  load connections. A split-phase customer with two 120 V legs therefore receives
  half the tested kW on each leg. Repeated loads on the same connection do not
  multiply injected power.
- **Controls:** allow baseline controls to settle, then freeze their state during
  the PV search. Load P/Q profiles are evaluated at the same sample and frozen.
  New PV uses constant P and Q=0 within the voltage-feasible range.
- **Feasibility:** all represented non-ground bus voltages must be in
  `[0.95, 1.05]` p.u. All non-ground line conductors and transformer windings must
  stay within normal current ratings. Line limits must be explicitly declared in
  the source line or linecode. Transformer limits use `NormHkVA`, each winding's
  kVA/kV, and the normal-to-primary-nameplate ratio. No implicit default rating is
  accepted. Protection coordination and equipment aging are outside this target.
- **Search:** start at 5 kW, double until a physical violation or a 2,000 kW
  ceiling, audit 17 points across the discovered interval, then bisect to a bracket
  at most 0.5 kW wide. The target is the **feasible lower bound**. Feasibility is
  assumed contiguous from zero until its first violation; the sampled audit can
  detect some departures but does not prove monotonicity or examine later feasible
  islands. These are **snapshot** labels, not annual hosting-capacity guarantees.

The original master launches 35,040 time steps and plotting commands. The pipeline
creates a separate `snapshot_master.dss` that loads the model without executing
those commands.

## Outputs

Under `data/processed/SFO_P1U_p1uhs0_1247--p1udt942/`:

| File | Contents |
| --- | --- |
| `snapshot.json` | Coincident per-load P/Q, sample index, baseline checks, engine version, thermal limits |
| `baseline_audit.json` | Snapshot selection and any rejected baselines |
| `graph.json` | Bus/component metadata, winding connections, impedance matrices, rooted topology |
| `labels.json` | Resumable per-bus results and all sampled feasibility checks |
| `labels.csv` | Compact label table with search bounds, statuses and solve times |
| `graph.pt` | Tensor dictionary loadable with `weights_only=True` |
| `feature_schema.json` | Feature ordering, units, masks, phase and batching conventions |
| `splits.json` | Feeder-grouped split manifest |
| `run.json` | Configuration, source hashes, pipeline hashes, dependency versions, fingerprint |
| `summary.json` | Label counts, HC range, topology and simulation timings |
| `validation.json` | Fresh-engine re-solves of every saved valid label's feasible/infeasible bracket |

The download manifest and SHA-256 hashes are under `data/raw/<feeder_id>/`.

Only `status=ok` creates a regression label. Other outcomes include
`baseline_violation`, `solver_failure`, `missing_ratings`, `nonmonotonic`, and
`ceiling_reached`. A ceiling result supplies a lower bound but is excluded from
ordinary regression. Baseline selection failures stop preparation and write an
audit; incompatible topology stops graph extraction.

`label_mask` selects valid targets; unlabeled `y=0` values are placeholders.
`candidate_mask` selects customer buses. A genuine bracketed zero-capacity target
can still have `label_mask=True`.

```python
import torch
from torch_geometric.data import Data

path = "data/processed/SFO_P1U_p1uhs0_1247--p1udt942/graph.pt"
data = Data.from_dict(torch.load(path, weights_only=True))
print(data.x.shape, data.edge_index.shape, data.label_mask.sum())
# Later: loss = criterion(prediction[data.label_mask], data.y[data.label_mask])
```

Edges are bidirectional for standard GNNs. `edge_direction`, `parent_index`,
`depth`, `up_order`, and `down_order` also support tree sweeps. Physical matrix
terminal ordering and local phase mappings are retained. These are raw features;
fit scaling on training feeders only. Tree traversal indices are local to this
graph; a future multi-feeder loader must offset them explicitly when batching.

One feeder is assigned to **train only**, with empty validation/test sets.
Snapshots and scenarios of a physical feeder must remain together when expanding
to the planned 70/15/15 feeder split. This pilot cannot measure generalization.

The extractor checks for a connected radial multigraph and preserves split-phase
three-winding transformers as one edge when they connect two distinct buses.
Extraction uses the source-connected component. Inactive tie-line stubs with no
enabled loads/PV are removed and listed in graph metadata; stranded loads/PV are
rejected. Shunt capacitors/reactors remain in the simulator and graph metadata,
without being mistaken for series tree edges. Meshed networks, partially open
lines, unsupported series components, and transformers with more than two distinct
terminal buses cause explicit errors. Existing PV is supported as
described below. Battery storage and non-PV generator scenarios are still rejected.

## Multi-feeder benchmark

The bounded pilot batch selects eight physical feeders from the 2016 source
metrics: urban/rural SFO cases at small (25–100), medium (250–500), and large
(800–1,500) customer counts, plus a small industrial GSO case and a large urban
AUS case. These size groups refer to **source customer counts**, not extracted
bus counts. Source metadata must report zero closed loops; actual topology is
still validated. Selection and exclusions are recorded rather than replacing
failed feeders with undisclosed alternatives.

```sh
.venv/bin/python -m solar_hc.batch --plan-only
.venv/bin/python -m solar_hc.batch
```

Settings are in `configs/multifeeder_pilot.json`. The default labels **up to 32
customer buses per usable feeder**, stratified across tree depths, and independently
re-solves three low/middle/high HC brackets. This is a sampled benchmark dataset;
other customer buses intentionally remain unlabeled. It does not launch training.

The runner downloads topology definitions first and checks the tree representation
before fetching annual profiles. Downloads share a checksum-verified source cache,
with hard links where supported. Batch downloads use 16 workers with one persistent
HTTP session per thread. Each feeder runs in an isolated process with a
five-minute default timeout and a maximum of 100 low-load baseline attempts.
Reaching that snapshot limit means feasibility was not established within the
budget; it does not prove the feeder has no feasible snapshot.

Outputs under `data/multifeeder_pilot_v3/` include:

- `selection.json`: selected feeder IDs, source metrics and customer counts.
- `batch.json`: job statuses, attempt history, settings and curation code hashes.
- `jobs/<job_id>/`: config, stage progress, logs, failure traceback and result.
- `datasets/<scenario>/`: source files, snapshots, graph exports and sampled labels.
- `report.json` / `report.csv`: wall-clock stage timings, peak memory, label coverage,
  validation counts, exclusions and errors. Storage reports distinguish logical
  file sizes from unique files / allocated bytes when hard links are present.
- `dataset_manifest.json` / `splits.json`: only usable, validated samples, split by
  physical feeder. `training_config.json` prepares their paths for a later run.

Repeated invocations skip completed and recorded failed/excluded jobs, and resume
interrupted jobs. Use `--retry-failed` to retry failures explicitly, `--max-jobs 1`
to execute one additional job, or `--output-dir data/another-batch` for a distinct
experiment. Labels already checkpointed inside an interrupted job are reused.
Dataset source/config/code changes require a separate experiment directory.

Wall time includes downloads, parsing, snapshot selection, labeling, exports,
sampled validation and process startup. Search-only timing is recorded separately.
Cache reuse and failures must be considered before extrapolating these results.

## Training corpus (deadline-bound, resumable)

`solar_hc.corpus` builds the largest dataset it can within a wall-clock budget.
It walks every eligible SMART-DS 2016 feeder in SFO, GSO and AUS (smallest and
already-cached first, cycling through environment/size strata) and runs one worker
process per region. Each physical feeder yields up to **24 graphs**: 4 seasons
(days 45/135/225/315, ±20-day seeded alternatives) × 3 hours (9:00, 12:00, 15:00)
× 2 PV scenarios (`base_timeseries`, `solar_low_batteries_none_timeseries`). Each
graph labels up to 128 depth-stratified customer buses. Settings live in
`configs/corpus_10h.json`; outputs go to `data/training_10h/`.

### Setup (once per machine)

```sh
git clone https://github.com/sidjha1/cs224w.git && cd cs224w
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest -q tests/test_corpus.py tests/test_batch.py   # sanity check
```

### Run, monitor, stop, resume

All commands run from the repository root.

```sh
python3 scripts/dataset.py start --hours 10    # first run: give it a wall-clock budget
python3 scripts/dataset.py status              # counts, splits, what each worker is doing
tail -f data/training_10h/supervisor.log       # progress line every 30 s
python3 scripts/dataset.py stop                # graceful; finished work is kept
python3 scripts/dataset.py resume --hours 6    # continue later with a new budget
```

The supervisor detaches from the terminal, so closing the shell is fine. On macOS
it holds `caffeinate` so the machine does not idle-sleep, but closing the lid or
shutting down still interrupts it. Nothing is lost: completed samples are final,
labels checkpoint after every bus, and failed or interrupted feeders are retried
on resume. Code changes do not block resuming. Changing settings in
`configs/corpus_10h.json` does, so copy the config and point `output_dir` at a
new directory for a different experiment.

### Downloads

All source data comes from the public OEDI bucket in AWS `us-west-2` (Oregon);
there is no European mirror and Transfer Acceleration is not enabled. Feeder
annual load profiles are the bottleneck. To speed this up:

- A **prefetcher** per region (started automatically, log in
  `data/training_10h/prefetch/<REGION>.log`) downloads the next three queued
  feeders into the shared cache `data/smartds_source_cache/` while workers label.
- Transatlantic paths can be lossy (some TCP connections trickle at ~10 KB/s while
  fresh ones run at >1 MB/s). Each file has a total time budget; slow transfers
  are abandoned and retried on a new connection (up to 8 attempts).
- Downloads stop when free disk space drops below 5 GiB (prefetch stops at 8 GiB).
  Finished feeders are compacted to the exact sampled profile rows, and cached
  annual profiles are evicted when space gets low.
- Per-bus search traces (`trials`) make `labels.json` ~1 MB per graph. Run
  `python3 scripts/archive_traces.py --watch 600` alongside the producer to move
  them, losslessly, into `labels_trials.json.gz` for finished feeders (about half
  the per-graph disk use). Training does not read the traces.

**Do not launch from a sandboxed agent or behind a VPN/socket filter.** A run
started inside a coding agent's network sandbox failed every download with
`ProxyError ... 403 Forbidden`; VPN clients with socket-filter extensions (e.g.
Cisco Secure Client) can stall command-line downloads. If downloads fail, check
`env | grep -i proxy` and run `curl -I https://oedi-data-lake.s3.amazonaws.com/`.

### Outputs (`data/training_10h/`)

- `summary.json`: validated counts, coverage by region/scenario/season, split sizes.
- `dataset_manifest.json`: validated, deduplicated, training-eligible samples only.
- `splits.json`: train/val/test split **by physical feeder** (all of a feeder's
  graphs stay together). Splits are regenerated as feeders arrive, so stop the run
  before training.
- `training_config.json`: ready for `solar_hc.learning.train` once stopped.
- `samples/<feeder>/<scenario>/<slot>/`: `graph.pt`, `graph.json`, `labels.json`,
  `snapshot.json`, `validation.json`, etc.
- `replay/`: compact source models and exact sampled profile rows for replay.
- `jobs/<feeder>/`: per-feeder worker log, progress, errors and result.

Buses without a valid label have `label_mask=False`; do not treat them as
zero-capacity. Snapshots are baseline-feasible seasonal/daytime AC operating
points, not annual worst cases. Ordering favors smaller and cached feeders, so
coverage is not population-representative.

Run the corpus on **one machine**. To continue an existing run, resume it on the
machine that holds `data/training_10h/`; starting elsewhere begins from scratch.

## Existing PV scenarios

The solar-low version of the same pilot feeder is configured separately:

```sh
.venv/bin/solar-hc run --config configs/sfo_pilot_pv_low.json
.venv/bin/solar-hc validate --config configs/sfo_pilot_pv_low.json
```

It writes to `data/solar_low/` and preserves the original zero-PV experiment.
The physical `feeder_id` remains identical across scenarios, so train/validation/
test splitting keeps those related graphs together.

Existing PV uses the **same profile sample as demand**. Its irradiance multiplier
and optional module-temperature profile are evaluated at that sample. Constant
weather is retained where no shape is specified. The native OpenDSS PV model
applies its source Pmpp, inverter kVA rating, efficiency/temperature curves, power
factor/kvar mode, cut-in/out, and enabled inverter controls during the baseline
solve. All time-varying profiles must share the normalized 15-minute time axis;
unsupported profile formats fail explicitly.

After baseline controls settle, each existing PV's actual terminal P/Q is recorded
and held fixed using a constant-P/Q source with the same electrical connection.
Baseline voltages must agree with the native PV solve to within `1e-5` p.u.
Transformer taps and capacitor states are saved for exact snapshot replay. The HC
search then varies **only the new candidate injection**. Existing inverter controls
do **not** readjust during that search; this is a fixed-dispatch snapshot target,
not hosting capacity with actively responding smart inverters.

The snapshot distinguishes **AC output at the selected time**, DC Pmpp nameplate,
and inverter kVA. For the solar-low pilot, the source has two PV systems with
13 kW DC nameplate, but output at a particular timestamp may be much lower.
Per-bus PV connections and P/Q are retained in `graph.json`; aggregate values and
source inverter-control definitions are retained in `snapshot.json`.

New exports use **15 node features**: the original 14 plus `existing_pv_kvar`.
`existing_pv_kw` now contains the actual existing AC injection. SweepGNN infers
input dimensions from the exported schema. Old 14-feature exports/checkpoints
remain readable, but cannot be mixed with new 15-feature exports in one run.
To regenerate the zero-PV pilot with this schema while retaining its old files:

```sh
.venv/bin/solar-hc run --data-dir data/base_v2
```

Dataset checkpoints reject changed source/code/settings. The new `--data-dir`
override lets each experiment use a separate directory without modifying a config.

To inspect existing PV and the new HC labels locally:

```sh
python3 scripts/visualize_feeder.py --data-dir data/solar_low/processed/SFO_P1U_p1uhs0_1247--p1udt942 --output outputs/visualizations/feeder-pv-low.html --open
```

Choose **Existing PV output** in the color selector, or hover over a bus to see
its existing kW/kvar output.

## Local graph visualization

Generate and open an interactive graph in your browser:

```sh
python3 scripts/visualize_feeder.py --open
```

The script uses only Python's standard library and reads the saved `graph.json`
and optional `labels.json`; it does not run simulations or training. The generated
`outputs/visualizations/feeder-local.html` works offline and can also be opened
directly or shared. The adjacent `scripts/feeder_viewer.html` is its reusable
template, so keep that file with the script.

Hover over a node for its type, nominal voltage, local demand, baseline voltage,
and HC when labeled. Switch between node roles, voltage levels, and HC; click a bus or use the dropdown
to highlight its path to the feeder head. A simplified customer connection shows
the transformer and voltage change. The page also explains the component types.

For another processed feeder or a different destination:

```sh
python3 scripts/visualize_feeder.py --data-dir data/processed/FEEDER_ID --output outputs/my-feeder.html --open
```

## SweepGNN

The implementation in `src/solar_hc/learning/model.py` follows the proposal:

1. **Upward:** each node combines its features with the **sum** of messages from
   its children, from leaves to root.
2. **Downward:** each node combines its upward state with a message from its
   parent's downward state, from root to leaves. A learned context vector replaces
   the missing parent at the root.
3. **Readout:** concatenate both states and predict nonnegative HC in AC kW.

Each direction has separate shared MLPs. Nodes at the same depth run together;
there is no fixed message-passing layer limit or recursive Python traversal.
The batch loader preserves the two component directions and handles multiple
trees, different depths and node orderings without cross-feeder messages.

To use the untrained model directly:

```python
from solar_hc.learning import SweepGNN
from solar_hc.learning.data import load_graph, collate_trees

graph = load_graph("data/processed/SFO_P1U_p1uhs0_1247--p1udt942/graph.pt")
batch = collate_trees([graph])
model = SweepGNN(node_dim=graph.x.shape[1], edge_dim=graph.down_attr.shape[1])
prediction_kw = model(batch)  # One prediction per bus, in the export's node order.
```

### SweepGNN in PyG (`MessagePassing`)

`src/solar_hc/learning/sweep_pyg.py` implements the same model with PyTorch Geometric:

- `SweepConv` is a `MessagePassing` layer. Its message is `psi([h_source, e])`, aggregated with sum or mean.
- `PyGSweepGNN` calls `SweepConv` once per tree depth, each time on the edges between two adjacent depth levels:
  - upward: children → parent, from the deepest level to the substation;
  - downward: parent → child, from the substation to the leaves.
- `level_schedule` computes this per-depth schedule once per forward pass: the node ids at each depth, and
  for each pair of adjacent depths the edges between them re-indexed locally, so every step runs on small
  per-level tensors rather than copying an N x hidden state for all nodes.
- It runs on the same PyG `Data`/`Batch` objects as the GCN baseline (`to_pyg(graph, stats=None)`). Edge
  direction is read from node depth, so PyG batching works unchanged.
- Parameters are the same as the original model's, so the trained checkpoints load directly. On 200 test
  graphs it gives identical predictions (max difference 0.0 kW). `tests/test_sweep_pyg.py` checks outputs and
  gradients for every ablation variant, and the trained checkpoints.
- The reported results were produced with `model.py`. The PyG version is about 1.6× slower per graph,
  because it builds the depth schedule on every call.

```python
from torch_geometric.data import Batch
from solar_hc.learning.pyg import to_pyg
from solar_hc.learning.sweep_pyg import PyGSweepGNN

model = PyGSweepGNN.from_checkpoint("runs/release/sweepgnn_main_final/main_s0/best.pt")
batch = Batch.from_data_list([to_pyg(load_graph(p), stats=None) for p in graph_paths])
prediction_kw = model(batch)
```

### Ablations and overrides

`SweepGNN(sweeps=..., edge_features=..., aggregation=...)` supports the ablations in the report plan.
The defaults reproduce the model above, and old checkpoints still load:

| option | effect |
|---|---|
| `sweeps="up"` | upward sweep only; each bus sees only its subtree (`HC = readout(u)`) |
| `sweeps="down"` | downward sweep only; `u_v` is replaced by a node encoder, so each bus sees only its path to the substation |
| `edge_features=False` | messages get no edge (impedance/rating) inputs |
| `aggregation="mean"` | mean instead of sum over children |
| `hidden_dim=32/128` | width |

Set them from the command line without editing configs (`--set` is repeatable; values are parsed as JSON):

```sh
.venv/bin/python -m solar_hc.learning.train --config data/training-corpus-2026-12-09/training_config.json \
  --output-dir runs/release/sweepgnn_up_s0 --threads 3 \
  --set batch_size=32 --set device=cpu --set sweeps=up --set seed=0
# region holdout: add --split-file configs/splits/holdout_GSO.json
```

Use `batch_size=32` and `device=cpu`: the release config's batch size of 4 is slow, and on a Mac MPS doesn't help.
One epoch takes about 40 s on a MacBook Air with other jobs running, using about 1.2 GB of RAM.
`configs/sweep_sweepgnn.json` (run with `scripts/sweep.py`) has the main runs (3 seeds), all ablations, the
three region holdouts and data scaling (10/25/50% of train feeders, `configs/splits/scale_*.json`; see
[docs/COLLABORATORS.md](docs/COLLABORATORS.md) §4b). In a sweep config, `"trainer": "sweepgnn"` selects this trainer, and other keys become `--set`.

### Training when ready

This section was written for the single-feeder pilot; for the release corpus use the commands in
[Quick start](#quick-start-install-train-evaluate-reproduce). No training starts on import. To launch it explicitly later:

```sh
.venv/bin/python -m solar_hc.learning.train --config configs/sweepgnn.json
```

The default config uses the existing pilot and a 64-dimensional hidden state.
Training uses AdamW, gradient clipping, and MAE **only on `label_mask=True`**.
Predictions and reported errors are in kW; the loss divides MAE by a fixed 100 kW
scale to control gradient magnitude. A softplus head guarantees nonnegative
predictions. Node/edge standardization is fitted using **training graphs only**
and saved as model buffers.

The loader reads explicit graph paths and a feeder split manifest. Multiple
snapshots of the same feeder follow that feeder's assignment. All loaded graphs
must use identical feature ordering, and feeders cannot appear in multiple splits.
Training paths resolve relative to the training config's own directory.

With the current single feeder, only training metrics are available; early
stopping and best-model selection stay disabled. Once validation feeders are
listed, validation MAE selects `best.pt` and controls early stopping. Test metrics
are computed only after training, using the selected checkpoint. The training
entry point never launches OpenDSS or regenerates data.

Outputs go to the configured experiment directory, initially `runs/sweepgnn/`:

- `last.pt`: final model, normalization, optimizer state, feature schema and config.
- `best.pt`: best validation checkpoint, produced only with validation feeders.
- `run.json`, `history.json`, `summary.json`: data hashes, split counts, settings,
  epoch metrics, timings and final evaluation.

The loop reports MAE/RMSE and false approval rates for 5/10/20 kW requests. A false
approval means predicted HC >= request while the conservative HC label < request;
the denominator is all approvals. A rate with no approvals is `null`. These rates
use the conservative point labels, not additional request-specific simulations.

Existing experiment outputs are protected from overwrite. For a new experiment,
use `--output-dir runs/another-experiment`. Saved optimizer state is available for
future resume support; the current CLI starts a fresh training run.

To load a trained checkpoint:

```python
import torch
from solar_hc.learning.model import load_checkpoint

model, metadata = load_checkpoint("runs/sweepgnn/last.pt")
with torch.no_grad():
    prediction_kw = model(batch)
```

## PyG baselines (GCN, GraphSAGE, GATv2, GINE)

`solar_hc.learning.pyg` converts each feeder tree to a PyG `Data` object with both
directions of every edge: parent→child carries the downstream component's features,
child→parent the upstream ones. Features are standardized with train-split statistics.
`MPNN` wraps the four convolutions with the same encoder, residual + LayerNorm blocks and
softplus kW head. `--layers L` is the number of message-passing rounds, i.e. *L* hops.
GATv2 and GINE use the 59 edge features; GCN and GraphSAGE don't.

```sh
.venv/bin/python -m solar_hc.learning.train_pyg --model gcn --layers 8 --edge-weight admittance --seed 0
.venv/bin/python -m solar_hc.learning.evaluate score runs/release/gcn_l8_h64_s0/predictions.csv.gz --model gcn-l8-admit --seed 0
```

Options: `--model gcn|sage|gatv2|gine`, `--layers`, `--hidden`, `--dropout`, `--weight-decay`,
`--lr`, `--batch-size` (32), `--epochs`, `--patience`, `--seed`, `--threads`, `--device cpu|mps|cuda`,
`--loss l1|log_l1|huber` (MAE in kW / MAE on log1p(kW) / Huber with δ = 100 kW),
`--scheduler none|plateau`, and `--edge-weight admittance` (GCN only: `1/(1+|z|/z_ref)`, where z_ref is the
median train line impedance). Each run writes `run.json`, `history.json`, `best.pt`, `summary.json`
and `predictions.csv.gz` to `runs/release/<model>_l<L>_h<H>_s<seed>/` (or `--out`).
On an M-series Mac, CPU is as fast as MPS. A 4-layer GCN takes about 6 s per epoch alone
(about 15 s with 3 runs in parallel) and about 3 GB of RAM.

**Sweeps:** `scripts/sweep.py <config.json> --workers 3 --threads 3` runs a JSON list of
configurations in parallel and scores each on **validation** only. It writes a ranked
`runs/release/<name>/summary.md`, and is resumable: finished runs are skipped. See
`configs/sweep_gcn.json`. GCN tuning results and the error analysis are in
[docs/gcn_baseline.md](docs/gcn_baseline.md). Final SweepGNN vs GCN results (ablations, region holdout,
data scaling) are in [docs/sweepgnn_results.md](docs/sweepgnn_results.md), with every number in
[docs/results_tables.md](docs/results_tables.md) (`python3 scripts/report_tables.py > docs/results_tables.md`).

## Shared evaluation (all baselines)

Every model, whether SweepGNN, PyG, LightGBM or a constant, writes one predictions file and is scored by
the same code, so results are directly comparable.

**Prediction format:** `predictions.csv.gz` with columns `sample,node,y_pred[,y_true]`.
`sample` is the sample directory under `data/training_10h/samples/`
(e.g. `SFO_P1U_.../base_timeseries/season1_hour9`) and `node` is the node index in its
`graph.pt`. Predict **every labeled node** (all splits is easiest). The scorer refuses
files that miss a node, and refuses `y_true` values that don't match the dataset (wrong version).

```python
from solar_hc.learning.evaluate import write_predictions, predict_tree_model
write_predictions("runs/gcn_s0/predictions.csv.gz", samples, nodes, y_pred, y_true)
# samples may be sample ids or graph.pt paths; TreeBatch models can use predict_tree_model(...)
```

`solar_hc.learning.train` (SweepGNN) writes `predictions.csv.gz` automatically.
For non-torch baselines, `load_index()` gives every labeled node with its split, label, depth and
metadata. See `solar_hc/learning/baselines.py` (train-median, depth-median) for a 20-line example.

```sh
# tune on val without recording
.venv/bin/python -m solar_hc.learning.evaluate score runs/gcn_s0/predictions.csv.gz --model gcn --split val --no-record
# final: score test once per (model, seed); writes results/<model>__seed<k>__test__<time>.json
.venv/bin/python -m solar_hc.learning.evaluate score runs/gcn_s0/predictions.csv.gz --model gcn --seed 0
# is A better than B? paired feeder bootstrap
.venv/bin/python -m solar_hc.learning.evaluate compare runs/sweep_s0/predictions.csv.gz runs/gcn_s0/predictions.csv.gz
# results table (mean +- std over seeds; a single seed shows its 95% CI)
.venv/bin/python -m solar_hc.learning.evaluate table
```

Metrics pool all labeled nodes of the split: MAE, RMSE, `mae_log` = mean |log1p(pred) − log1p(true)|
(scale-free, robust to the 20 MW tail), the fraction within 20% of the label, R² and bias. There are also
false-approval rates (predicted ≥ request but label < request, over approvals) and missed-approval rates
(label ≥ request but predicted < request, over feasible buses) at 5/10/20/50/100 kW. Labels have a median
of about 32 kW, so the 5–10 kW requests are almost always feasible; 20 and 50 kW are the informative ones. 95% CIs
**resample whole feeders**, since the 24 snapshots of a feeder are correlated. Breakdowns cover region,
environment, scenario, season, hour, node depth, feeder size and label range (`label_bin_kw`: <50, 50–200,
200–1000, ≥1000 kW). `--splits configs/splits/holdout_<R>.json` (a global option, before `score`/`compare`/`table`; also accepted by
`train_pyg --splits`, `train --split-file` and `baselines --splits`) runs a **region holdout**; see
[docs/COLLABORATORS.md](docs/COLLABORATORS.md) §4a. `--min-nodes 20` (on `score`, `compare` and `table`) drops feeders with fewer than 20 buses;
those results are recorded separately. Note that **buses ≥ 1 MW (under 1% of buses) carry 57–72% of the
total kW error**, so always report `mae_log` and the label-range breakdown next to MAE
(see [docs/gcn_baseline.md](docs/gcn_baseline.md)). Commit the small `results/*.json` files;
`runs/` (predictions, checkpoints) is gitignored.

## Reproduce the core test figures

From the repository root, generate all five sorted charts using the committed
`results/*.json` scores and Matplotlib:

```sh
uv run --no-project --with matplotlib python scripts/plot_core_results.py
```

With an existing Python environment, install Matplotlib with `python -m pip install matplotlib`
and run `python scripts/plot_core_results.py`. The script writes PNGs and vector PDFs to
`docs/figures/core/`. For one figure at a different request size, use, for example,
`python scripts/plot_core_results.py --chart f1 --request-kw 20 --out figures/`.
Supported request sizes are 5, 10, 20, 50 (default), and 100 kW.

Each bar averages three seed-level scores on the same 59 test feeders. Whiskers show
one sample standard deviation across seeds. Models are ordered best first for each metric.

- **MAE and log MAE** measure absolute error in kW and absolute error after applying
  the natural log of one plus capacity, respectively.
- **False approvals** are the percentage of approved requests that exceed actual capacity.
  **False rejections** are the percentage of feasible requests that the model rejects.
  A request is approved when predicted capacity meets or exceeds its size, and feasible
  when actual capacity meets or exceeds its size.
- **F1** is the harmonic mean of approval precision and recall, computed for each seed
  before averaging. Higher values are better.

## Reproduce the held-out region figures

```sh
uv run --no-project --with matplotlib python scripts/plot_heldout_results.py --metric mae_log
```

This reproduces the blog’s sorted mean absolute log error chart for each of AUS, GSO, and SFO to `docs/figures/heldout/`
in PNG and vector PDF formats. Use `--out PATH` to choose another directory.
Each chart uses the full held-out region for testing and ranks the nine models by
mean absolute log error across seeds 0, 1, and 2. Error bars show one sample standard deviation.
The three charts share a common scale. Use `--metric mae_kw` for the kW MAE charts.

## Sources

- [SMART-DS OEDI dataset](https://data.openei.org/submissions/2981)
- [SMART-DS user guide](https://oedi-data-lake.s3.amazonaws.com/SMART-DS/v1.0/User_Guide/Readme.pdf)
- [OpenDSSDirect installation and macOS support](https://dss-extensions.org/OpenDSSDirect.py/notebooks/Installation.html)
- [OpenDSS control modes](https://opendss.epri.com/ControlMode.html)
