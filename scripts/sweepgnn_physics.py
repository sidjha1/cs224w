"""Does SweepGNN learn the quantities of the classical backward/forward sweep?

1. A linearized backward/forward sweep (LinDistFlow) on each graph's own features:
   backward (leaves -> root): branch power flow = net load of the subtree below each edge;
   forward (root -> leaves): voltage drop across each edge from that flow and the edge impedance.
   Validated against the OpenDSS base-case voltages stored as node features.
2. Physics quantities per node: subtree flow (backward), path resistance / voltage sensitivity to
   an injection at the node (forward), and linear voltage- and thermal-limited hosting capacity.
3. Linear (ridge) probes from SweepGNN hidden states to those quantities, fitted on validation
   graphs and scored on test graphs. Controls: raw node features, a randomly initialized SweepGNN.
4. Counterfactual: scale every line's R and X by 1.25 and compare the model's change in predicted
   hosting capacity with the physics estimate's change.

Usage:
    PYTHONPATH=src python scripts/sweepgnn_physics.py --dataset DATA --runs RUNS [--graphs 150]
e.g. --dataset data/training-corpus-2026-12-09 --runs runs/release. Writes a JSON of all results to
--out (default docs/figures/data/sweepgnn_physics.json); the write-up is docs/sweepgnn_physics.md.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from solar_hc.learning.data import load_graph
from solar_hc.learning.pyg import to_pyg
from solar_hc.learning.sweep_pyg import PyGSweepGNN

V_MAX = 1.05  # simulator voltage limit, pu


# ----------------------------------------------------------------------------- physics
class Physics:
    """Per-node quantities from a linearized backward/forward sweep on one graph.

    Args:
        graph: a loaded graph (solar_hc.learning.data.load_graph) with raw, unnormalized features.
        line_scale: multiplier on every line's R and X (ohm), for the counterfactual.

    Main attributes (numpy arrays over nodes): p_sub / q_sub (subtree net load, kW / kvar),
    size (subtree node count), v_lin (linear voltage estimate, pu), r_path (series line
    resistance to the substation, ohm), sens (pu voltage rise per kW injected at the node),
    hc_volt / hc_th / hc_phys (voltage-, thermal- and overall linear HC, kW) and binding
    ('voltage' or 'thermal', whichever limit is smaller).
    """

    def __init__(self, graph, line_scale=1.0):
        nf, ef = graph.schema["node_features"], graph.schema["edge_features"]
        x, e = graph.x.double().numpy(), graph.down_attr.double().numpy()  # e[child] = parent->child edge
        n = len(x)
        col = lambda name: e[:, ef.index(name)]
        node = lambda name: x[:, nf.index(name)]
        parent, depth = graph.parent_index.numpy(), graph.depth.numpy()
        self.parent, self.depth = parent, depth
        child = parent >= 0
        root = int(np.where(~child)[0][0])
        order_down = np.argsort(depth, kind="stable")
        order_up = order_down[::-1]

        kv = node("kv_base_ln")
        p_net = node("load_kw") - node("existing_pv_kw")
        q_net = node("load_kvar") - node("existing_pv_kvar")
        v_dss = node("voltage_max_pu")
        phases = node("phase_1") + node("phase_2") + node("phase_3")
        secondary = kv < 0.2  # 120/240 V split-phase service: one single-phase circuit
        n_inj = np.where(secondary | (phases <= 1), 1, np.where(phases >= 3, 3, 2)).astype(float)
        self.n_inj, self.is_load = n_inj, node("is_load") > 0

        # Backward sweep: branch flow into each node = net load of its subtree (lossless).
        pb, qb = p_net.copy(), q_net.copy()
        size = np.ones(n)
        for v in order_up:
            p = parent[v]
            if p >= 0:
                pb[p] += pb[v]; qb[p] += qb[v]; size[p] += size[v]
        self.p_sub, self.q_sub, self.size = pb, qb, size

        # Edge impedance per phase, for a balanced injection (n = edge phases) and a 1-phase one.
        is_line, is_tx = col("is_line") > 0, col("is_transformer") > 0
        is_reg = col("is_regulator") > 0
        R = np.stack([col(f"r_{i}{j}_ohm") for i in range(3) for j in range(3)], 1).reshape(n, 3, 3) * line_scale
        X = np.stack([col(f"x_{i}{j}_ohm") for i in range(3) for j in range(3)], 1).reshape(n, 3, 3) * line_scale
        diag_r = np.einsum("nii->ni", R)
        present = diag_r > 0
        n_edge = np.maximum(present.sum(1), 1).astype(float)

        def seq(M):
            """Per-edge (mean self, mean mutual, 2-wire loop) impedance from 3x3 phase matrices M (ohm)."""
            d = np.einsum("nii->ni", M)
            self_mean = np.where(present, d, 0).sum(1) / n_edge
            off = (M.sum((1, 2)) - d.sum(1))
            pairs = n_edge * (n_edge - 1)
            mutual = np.where(pairs > 0, off / np.maximum(pairs, 1), 0)
            loop = np.where(present[:, 0] & present[:, 1], d[:, 0] + d[:, 1] - 2 * M[:, 0, 1], self_mean)
            return self_mean, mutual, loop

        r_self, r_mut, r_loop = seq(R)
        x_self, x_mut, x_loop = seq(X)
        # Secondary triplex: the 240 V loop is one circuit at 2 x kv_ln.
        sec_line = is_line & secondary & (n_edge == 2)
        v_line = np.where(sec_line, 2 * kv, kv)
        n_line = np.where(sec_line, 1, n_edge)
        r_bal = np.where(sec_line, r_loop, np.where(n_line > 1, r_self - r_mut, r_self))
        x_bal = np.where(sec_line, x_loop, np.where(n_line > 1, x_self - x_mut, x_self))
        r_one = np.where(sec_line, r_loop, r_self)
        x_one = np.where(sec_line, x_loop, x_self)

        tx_r = (col("wdg_1_r_percent") + col("wdg_2_r_percent")) / 100
        tx_x = col("xhl_percent") / 100
        tx_kva = col("wdg_1_kva")
        tx_n = np.where(secondary, 1, np.minimum(np.maximum(phases, 1), 3))

        def drop_coeff(r_line, x_line, n_ph, n_inj_):
            """pu voltage drop per kW (a) and per kvar (b) flowing through each edge."""
            a = np.zeros(n); b = np.zeros(n)
            m = is_line & child
            a[m] = r_line[m] / (n_inj_[m] * v_line[m] ** 2 * 1000)
            b[m] = x_line[m] / (n_inj_[m] * v_line[m] ** 2 * 1000)
            m = is_tx & child & (tx_kva > 0)
            share = tx_kva[m] * np.minimum(n_inj_[m], tx_n[m]) / tx_n[m]
            a[m] = tx_r[m] / share
            b[m] = tx_x[m] / share
            return a, b

        # Forward sweep with the existing flows (balanced), reset at regulators to the OpenDSS value.
        a_bal, b_bal = drop_coeff(r_bal, x_bal, n_line, np.where(sec_line, 1, n_line))
        v_lin = np.zeros(n)
        v_lin[root] = v_dss[root]
        for v in order_down:
            p = parent[v]
            if p < 0:
                continue
            v_lin[v] = v_dss[v] if is_reg[v] else v_lin[p] - (a_bal[v] * pb[v] + b_bal[v] * qb[v])
        self.v_lin, self.v_dss, self.root = v_lin, v_dss, root
        self.has_reg = bool(is_reg.any())

        # Voltage sensitivity to an injection at each node (pu per kW, unity power factor),
        # for that node's own phase count: sum of per-edge drop coefficients along the path.
        a1, _ = drop_coeff(r_one, x_one, n_line, np.ones(n))
        a3, _ = drop_coeff(r_bal, x_bal, n_line, np.where(sec_line, 1, np.minimum(n_line, 3)))
        s1, s3 = np.zeros(n), np.zeros(n)
        r_path = np.zeros(n)  # plain series resistance to the substation, ohm (lines only)
        for v in order_down:
            p = parent[v]
            if p >= 0:
                s1[v] = s1[p] + a1[v]; s3[v] = s3[p] + a3[v]
                r_path[v] = r_path[p] + (r_self[v] if is_line[v] else 0.0)
        self.r_path = r_path
        sens = np.where(n_inj == 1, s1, s3)
        self.sens = sens

        # Voltage-limited HC: an injection P at v raises node u by s_lca(u,v) * P, so
        # HC_volt(v) = min over ancestors a of v of (V_MAX - max V in subtree(a)) / s_a.
        vsub = v_dss.copy()
        for v in order_up:
            p = parent[v]
            if p >= 0:
                vsub[p] = max(vsub[p], vsub[v])
        hc_volt = {}
        for k, s in ((1, s1), (3, s3)):
            g = np.where(s > 0, np.maximum(V_MAX - vsub, 0) / np.maximum(s, 1e-12), np.inf)
            path_min = g.copy()
            for v in order_down:
                p = parent[v]
                if p >= 0:
                    path_min[v] = min(path_min[v], path_min[p])
            hc_volt[k] = path_min
        self.hc_volt = np.where(n_inj == 1, hc_volt[1], hc_volt[3])

        # Thermal-limited HC: every edge on the path carries existing flow minus the injection.
        amps, kva_norm = col("normal_amps"), col("normal_kva")
        cap_ph = np.full(n, np.inf)  # per-phase kVA capacity of the edge into each node
        m = is_line & child & (amps > 0)
        cap_ph[m] = amps[m] * v_line[m]
        m = is_tx & child & (kva_norm > 0)
        cap_ph[m] = kva_norm[m] / tx_n[m]
        n_e = np.where(is_tx, tx_n, n_line)
        hc_th = {}
        for k in (1, 2, 3):
            n_k = np.minimum(k, n_e)
            head = n_k * (pb / n_e + np.sqrt(np.maximum(cap_ph ** 2 - (qb / n_e) ** 2, 0)))
            head = np.where(np.isfinite(cap_ph) & child, head, np.inf)
            path_min = head.copy()
            for v in order_down:
                p = parent[v]
                if p >= 0:
                    path_min[v] = min(path_min[v], path_min[p])
            hc_th[k] = path_min
        self.hc_th = np.select([n_inj == 1, n_inj == 2], [hc_th[1], hc_th[2]], hc_th[3])
        self.hc_phys = np.maximum(np.minimum(self.hc_volt, self.hc_th), 0)
        self.binding = np.where(self.hc_volt <= self.hc_th, "voltage", "thermal")


# ----------------------------------------------------------------------------- model states
def states(model, data):
    """Return (upward, downward) hidden states per node; upward is None for the down-only model."""
    captured = {}
    def hook(module, inputs, output):  # must return None, or it would replace the readout output
        """Capture the readout's input: the concatenated [upward, downward] node states."""
        captured["h"] = inputs[0].detach()

    handle = model.readout.register_forward_hook(hook)
    with torch.no_grad():
        pred = model(data)
    handle.remove()
    h = captured["h"].numpy()
    hd = model.hidden_dim
    if model.sweeps == "both":
        return h[:, :hd], h[:, hd:], pred.numpy()
    return None, h, pred.numpy()


def ridge_r2(train_X, train_y, test_X, test_y, alphas=(1e-3, 1e-2, 1e-1, 1, 10, 100)):
    """Linear probe: standardize, pick alpha on a 20% slice of the training rows, score R^2 on test."""
    mu, sd = train_X.mean(0), train_X.std(0) + 1e-8
    A, B = (train_X - mu) / sd, (test_X - mu) / sd
    ym = train_y.mean()
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(A)); cut = len(A) // 5
    va, tr = idx[:cut], idx[cut:]

    def fit(M, y, alpha):
        """Closed-form ridge weights (last entry = unpenalized intercept) on the centered target."""
        M1 = np.hstack([M, np.ones((len(M), 1))])
        reg = alpha * np.eye(M1.shape[1]); reg[-1, -1] = 0
        return np.linalg.solve(M1.T @ M1 + reg, M1.T @ (y - ym))

    def pred(M, w):
        """Ridge prediction for rows M with weights w."""
        return np.hstack([M, np.ones((len(M), 1))]) @ w + ym

    best = min(alphas, key=lambda a: np.mean((pred(A[va], fit(A[tr], train_y[tr], a)) - train_y[va]) ** 2))
    w = fit(A, train_y, best)
    resid = pred(B, w) - test_y
    return 1 - np.mean(resid ** 2) / np.var(test_y)


def spearman(a, b):
    """Spearman rank correlation (ties broken by order rather than averaged)."""
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


# ----------------------------------------------------------------------------- main
def main():
    """Sample val/test graphs, run the physics and the models on them, and write the four analyses."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--runs", required=True, help="runs/release directory with the SweepGNN checkpoints")
    parser.add_argument("--graphs", type=int, default=150, help="graphs per split (val for fitting, test for scoring)")
    parser.add_argument("--out", default="docs/figures/data/sweepgnn_physics.json")
    args = parser.parse_args()

    dataset, runs = Path(args.dataset), Path(args.runs)
    splits = json.loads((dataset / "splits.json").read_text())
    all_paths = sorted((dataset / "samples").glob("*/*/*/graph.pt"))
    rng = random.Random(0)
    pick = {}
    for split in ("val", "test"):
        feeders = set(splits[split])
        paths = [p for p in all_paths if p.parents[2].name in feeders]
        pick[split] = rng.sample(paths, min(args.graphs, len(paths)))

    models = {
        "sweepgnn": PyGSweepGNN.from_checkpoint(runs / "sweepgnn_main_final/main_s0/best.pt"),
        "sweepgnn_down": PyGSweepGNN.from_checkpoint(runs / "sweepgnn_down_final/down_only_s0/best.pt"),
    }
    torch.manual_seed(0)
    trained = models["sweepgnn"]
    random_model = PyGSweepGNN(**trained.config)
    for name in ("node_mean", "node_std", "edge_mean", "edge_std"):  # same input scaling, random weights
        getattr(random_model, name).copy_(getattr(trained, name))
    models["sweepgnn_random"] = random_model.eval()

    rows = {split: [] for split in pick}
    cf_rows = []
    volt_check = []
    for split, paths in pick.items():
        for path in paths:
            g = load_graph(path)
            ph = Physics(g)
            data = to_pyg(g, stats=None)
            rec = {"x": g.x.numpy(), "y": g.y.numpy(), "mask": g.label_mask.numpy(), "ph": ph,
                   "nf": g.schema["node_features"]}
            for name, model in models.items():
                up, down, pred = states(model, data)
                rec[name] = (up, down, pred)
            rows[split].append(rec)
            if not ph.has_reg:
                nonroot = ph.parent >= 0
                volt_check.append(np.stack([ph.v_dss[ph.root] - ph.v_dss[nonroot],
                                            ph.v_dss[ph.root] - ph.v_lin[nonroot]], 1))
            if split == "test":
                # Counterfactual: all line impedances x1.25, voltages held at their base values.
                g2 = load_graph(path)
                ef = g2.schema["edge_features"]
                cols = [ef.index(f"{c}_{i}{j}_ohm") for c in "rx" for i in range(3) for j in range(3)]
                for attr in (g2.down_attr, g2.up_attr):
                    line = attr[:, ef.index("is_line")] > 0
                    attr[line.nonzero(as_tuple=True)[0][:, None], torch.tensor(cols)] *= 1.25
                ph2 = Physics(g, line_scale=1.25)
                d2 = to_pyg(g2, stats=None)
                m = g.label_mask.numpy()
                out = {"phys0": ph.hc_phys[m], "phys1": ph2.hc_phys[m], "binding": ph.binding[m]}
                for name in ("sweepgnn", "sweepgnn_down"):
                    with torch.no_grad():
                        out[name + "0"] = rec[name][2][m]
                        out[name + "1"] = models[name](d2).numpy()[m]
                cf_rows.append(out)

    results = {"graphs": {k: len(v) for k, v in pick.items()}}

    # 1. Solver check against OpenDSS.
    vc = np.concatenate(volt_check)
    results["solver_check"] = {
        "nodes": int(len(vc)),
        "pearson_drop": float(np.corrcoef(vc[:, 0], vc[:, 1])[0, 1]),
        "spearman_drop": spearman(vc[:, 0], vc[:, 1]),
        "median_abs_err_pu": float(np.median(np.abs(vc[:, 0] - vc[:, 1]))),
        "p95_abs_err_pu": float(np.percentile(np.abs(vc[:, 0] - vc[:, 1]), 95)),
        "median_dss_drop_pu": float(np.median(np.abs(vc[:, 0]))),
    }

    # 2. How well does the linear physics estimate track the OpenDSS labels?
    def labeled(split, fn):
        """Concatenate per-graph array fn(record) over labeled nodes of every graph in `split`."""
        return np.concatenate([fn(r)[r["mask"]] for r in rows[split]])

    y = labeled("test", lambda r: r["y"])
    hc_phys = labeled("test", lambda r: r["ph"].hc_phys)
    binding = labeled("test", lambda r: r["ph"].binding)
    pred_s = labeled("test", lambda r: r["sweepgnn"][2])
    pred_d = labeled("test", lambda r: r["sweepgnn_down"][2])
    finite = np.isfinite(hc_phys)
    results["physics_estimate"] = {
        "labeled_nodes": int(len(y)),
        "finite_fraction": float(finite.mean()),
        "binding_voltage_fraction": float((binding[finite] == "voltage").mean()),
        "spearman_phys_vs_label": spearman(hc_phys[finite], y[finite]),
        "spearman_sweepgnn_vs_label": spearman(pred_s, y),
        "spearman_sweepgnn_vs_phys": spearman(pred_s[finite], hc_phys[finite]),
        "spearman_down_vs_phys": spearman(pred_d[finite], hc_phys[finite]),
        "median_ratio_phys_over_label": float(np.median(hc_phys[finite] / np.maximum(y[finite], 1e-3))),
        "mae_log_phys": float(np.mean(np.abs(np.log1p(hc_phys[finite]) - np.log1p(y[finite])))),
    }

    # 3. Probes. All nodes for structural/flow targets; labeled (customer) nodes for HC targets.
    def build(split, feat_fn, target_fn, labeled_only):
        """Stack (features, target) rows over a split, dropping non-finite targets."""
        F, T = [], []
        for r in rows[split]:
            f, t = feat_fn(r), target_fn(r)
            keep = r["mask"] if labeled_only else np.ones(len(t), bool)
            keep = keep & np.isfinite(t)
            F.append(f[keep]); T.append(t[keep])
        return np.concatenate(F), np.concatenate(T)

    slog = lambda v: np.sign(v) * np.log1p(np.abs(v))
    targets = {
        # backward-sweep (upward) quantities
        "subtree_flow_kw": (lambda r: slog(r["ph"].p_sub), False, "up"),
        "subtree_size": (lambda r: np.log(r["ph"].size), False, "up"),
        # forward-sweep (downward) quantities
        "path_resistance": (lambda r: np.log1p(r["ph"].r_path * 1000), False, "down"),
        "voltage_sensitivity": (lambda r: np.log(np.maximum(r["ph"].sens, 1e-9)), True, "down"),
        "voltage_limited_hc": (lambda r: np.log1p(np.minimum(r["ph"].hc_volt, 1e5)), True, "down"),
        "thermal_limited_hc": (lambda r: np.log1p(np.minimum(r["ph"].hc_th, 1e5)), True, "down"),
        "physics_hc": (lambda r: np.log1p(np.minimum(r["ph"].hc_phys, 1e5)), True, "down"),
    }
    feature_sets = {
        "node features (input)": lambda r: r["x"],
        # Control: the state might encode a quantity only because it correlates with the output.
        "SweepGNN prediction only": lambda r: np.log1p(r["sweepgnn"][2])[:, None],
        "node features + prediction": lambda r: np.hstack([r["x"], np.log1p(r["sweepgnn"][2])[:, None]]),
        "SweepGNN upward state": lambda r: r["sweepgnn"][0],
        "SweepGNN downward state": lambda r: r["sweepgnn"][1],
        "random-weight upward state": lambda r: r["sweepgnn_random"][0],
        "random-weight downward state": lambda r: r["sweepgnn_random"][1],
        "down-only SweepGNN state": lambda r: r["sweepgnn_down"][1],
    }
    probes = {}
    for tname, (tfn, lab, kind) in targets.items():
        probes[tname] = {"sweep": kind}
        for fname, ffn in feature_sets.items():
            A, a = build("val", ffn, tfn, lab)
            B, b = build("test", ffn, tfn, lab)
            probes[tname][fname] = float(ridge_r2(A, a, B, b))
    results["probe_r2"] = probes

    # 4. Counterfactual elasticity: d log HC / d log(line impedance), by binding constraint.
    cf = {k: np.concatenate([c[k] for c in cf_rows]) for k in cf_rows[0]}
    el = lambda a0, a1: np.log(np.maximum(a1, 1e-3) / np.maximum(a0, 1e-3)) / np.log(1.25)
    ok = np.isfinite(cf["phys0"]) & np.isfinite(cf["phys1"]) & (cf["phys0"] > 0)
    counter = {}
    for group in ("voltage", "thermal"):
        m = ok & (cf["binding"] == group)
        counter[group] = {"nodes": int(m.sum()),
                          "physics": float(np.median(el(cf["phys0"][m], cf["phys1"][m]))),
                          "sweepgnn": float(np.median(el(cf["sweepgnn0"][m], cf["sweepgnn1"][m]))),
                          "sweepgnn_down": float(np.median(el(cf["sweepgnn_down0"][m], cf["sweepgnn_down1"][m])))}
    counter["spearman_elasticity_sweepgnn_vs_physics"] = spearman(
        el(cf["sweepgnn0"][ok], cf["sweepgnn1"][ok]), el(cf["phys0"][ok], cf["phys1"][ok]))
    results["counterfactual_line_impedance_x1.25"] = counter

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
