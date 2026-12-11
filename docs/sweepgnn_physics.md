# Does SweepGNN learn the physics of the backward/forward sweep?

Script: `scripts/sweepgnn_physics.py` (results in `docs/figures/data/sweepgnn_physics.json`).
150 random validation graphs (probe fitting) and 150 random test graphs (scoring), seed 0.
Models: SweepGNN `main_s0`, down-only SweepGNN `down_only_s0`, and a randomly initialized SweepGNN
with the same architecture and input scaling (control).

## 1. A classical solver on our graphs

We did not rerun OpenDSS (the source feeder models are not stored locally). Instead the script runs a
linearized backward/forward sweep (LinDistFlow) on each graph's own features:

- **Backward sweep (leaves → root):** the power flowing into each node is the net load
  (load − existing solar) of its subtree, ignoring losses.
- **Forward sweep (root → leaves):** each node's voltage is its parent's minus the drop across the
  edge, `ΔV ≈ (R·P + X·Q) / V²` (per phase, with lines in ohms and transformers in percent impedance
  on their own kVA base). Regulators are reset to the OpenDSS voltage.

Check against the OpenDSS base-case voltages stored as node features (153,231 nodes on feeders without
regulators): rank correlation of the voltage drop 0.86, Pearson 0.78, median absolute error 0.0015 pu
against a median drop of 0.0087 pu (95th percentile error 0.015 pu). A good first-order approximation,
not an exact solver; unbalanced phases and split-phase secondaries are simplified.

From the sweep, per node:

| Quantity | Sweep | Meaning |
|---|---|---|
| Subtree flow (kW) | backward | power through the edge above the node |
| Subtree size | backward | structural control |
| Path resistance (Ω) | forward | series line resistance to the substation, raw ohms |
| Voltage sensitivity (pu/kW) | forward | voltage rise per kW injected at the node, per unit, along its path |
| Voltage-limited HC | forward | largest injection before any node exceeds 1.05 pu (linear model) |
| Thermal-limited HC | forward | largest injection before any line or transformer on the path exceeds its rating |
| Physics HC | both | min of the two |

**The physics estimate alone ranks the OpenDSS labels well** (Spearman 0.94, median ratio to the label
0.96), but it is far less accurate than the GNNs: mae_log 0.21, against 0.015 for SweepGNN and 0.06 for
GCN and LightGBM. 41% of test meters are voltage-limited under this estimate, 59% thermal-limited.

## 2. Probes: which hidden state encodes which quantity?

Ridge regression from each feature set to each quantity, fitted on validation graphs, R² on test graphs
(1 = perfectly decodable). Customer meters only for the HC targets; all nodes otherwise.

| Quantity (sweep) | Node features | Prediction only | Features + prediction | Upward state | Downward state | Random upward | Random downward | Down-only state |
|---|---|---|---|---|---|---|---|---|
| Subtree flow (backward) | 0.63 | 0.18 | 0.65 | 0.62 | 0.55 | **0.71** | 0.60 | 0.65 |
| Subtree size (backward) | 0.73 | 0.08 | 0.73 | 0.74 | 0.64 | **0.80** | 0.75 | 0.63 |
| Path resistance, ohms (forward) | 0.28 | 0.12 | 0.35 | 0.29 | 0.38 | 0.36 | −2.57 | **0.47** |
| Voltage sensitivity (forward) | 0.52 | 0.76 | 0.88 | 0.66 | **0.96** | 0.67 | 0.25 | **0.97** |
| Voltage-limited HC (forward) | 0.53 | 0.74 | 0.89 | 0.68 | **0.96** | 0.69 | 0.46 | **0.96** |
| Thermal-limited HC (forward) | 0.74 | 0.98 | 0.98 | 0.82 | 0.98 | 0.80 | 0.88 | 0.99 |
| Physics HC | 0.58 | 0.90 | 0.97 | 0.74 | 0.96 | 0.73 | 0.38 | 0.98 |

**Reading.**

- **The trained downward state encodes the forward-sweep voltage sensitivity.** R² 0.96 against 0.25
  for the same architecture with random weights, 0.52 for the input features, and 0.88 for the input
  features plus the model's own prediction. The unexplained variance falls from 12% to 4%, so the state
  carries path-sensitivity information beyond what its output implies. Same for voltage-limited HC
  (0.96 vs 0.89). Training created this: random weights do not have it.
- **It encodes the per-unit sensitivity, not raw ohms.** Path resistance in ohms is barely decodable
  from any state (≤ 0.47). Raw ohms mix voltage levels (a 240 V service drop and a 12.47 kV line are not
  comparable), and the voltage-normalized quantity is what sets voltage rise.
- **No evidence that the upward state learned the backward-sweep flows.** Subtree flow and size are
  as decodable from the random-weight upward state (0.71, 0.80) as from the trained one (0.62, 0.74),
  and mostly from the input features already (the base-case voltages reflect the flows). Sum
  aggregation over a subtree encodes subtree totals by construction, trained or not. This matches the
  ablation result that the downward sweep carries the model and that down-only SweepGNN is the most
  accurate in kW.
- **Thermal-limited and total physics HC add nothing beyond the prediction** (prediction alone 0.98
  and 0.90; features + prediction 0.97). For thermal-limited meters the physics estimate is close to
  the label itself, so these rows cannot separate "knows the physics" from "knows the answer".

## 3. Counterfactual: change the impedances, does the prediction move like physics?

Every line's R and X scaled by 1.25 (transformers unchanged; base-case voltage features held fixed).
Median elasticity `d log HC / d log Z` on test meters, grouped by the physics estimate's binding limit:

| Meters | Count | Physics estimate | SweepGNN | Down-only SweepGNN |
|---|---|---|---|---|
| Voltage-limited | 5,294 | −0.31 | −0.15 | −0.19 |
| Thermal-limited | 7,672 | 0.00 | 0.01 | 0.00 |

Rank correlation between SweepGNN's and the physics elasticities across meters: 0.63.

**Reading.** The models respond to line impedance only where physics says it matters: predicted HC falls
for voltage-limited meters and is unchanged for thermal-limited ones, which depend on ratings, not
impedance. The response has the right sign and about half the physics magnitude. Elasticities are
below 1 in magnitude even for physics because transformer impedance, unchanged here, is part of each path.

## Caveats

- The reference solver is linearized and single-phase-equivalent (rank correlation 0.86 with OpenDSS
  voltage drops), so the physics quantities are approximations.
- Linear probes on one seed of each model; R² depends on the probe's capacity. Nonlinear probes would
  raise all rows, including the controls.
- The counterfactual holds the voltage features fixed, which real physics would change, and moves
  inputs off the training distribution.
