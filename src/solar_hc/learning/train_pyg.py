"""Train a PyG baseline (GCN / GraphSAGE / GATv2 / GINE) on the frozen release.

    python -m solar_hc.learning.train_pyg --model gcn --layers 4 --seed 0
    python -m solar_hc.learning.evaluate score runs/release/gcn_l4_h64_s0/predictions.csv.gz --model gcn-l4 --seed 0

Same objective as SweepGNN: MAE in kW on labeled buses (divided by a fixed
100 kW scale), AdamW, gradient clipping, train-only feature standardization,
best checkpoint by validation MAE with early stopping. Test is evaluated only
by the shared scorer, from predictions.csv.gz.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch_geometric.loader import DataLoader

from .data import fit_feature_stats, load_splits
from .evaluate import DEFAULT_DATASET, write_predictions
from .pyg import KINDS, MPNN, USES_EDGE_ATTR, impedance_magnitude, to_pyg
from .train import choose_device, loss_fn  # noqa: F401 (loss_fn re-exported)


def load_dataset(root, keep_edge_attr=True, edge_weight="none", split_file=None):
    """Load and split the release dataset and convert every graph to PyG ``Data``.

    Features are standardized with train-split statistics. With ``edge_weight="admittance"`` the
    GCN edge weight is 1 / (1 + |z| / median train |z|). Returns ``(data per split, schema, ref)``.
    """
    root = Path(root).resolve()
    config = json.loads((root / "training_config.json").read_text())
    paths = [str((root / p).resolve()) if not Path(p).is_absolute() else p for p in config["graphs"]]
    groups, schema, _ = load_splits(paths, Path(split_file).resolve() if split_file else root / config.get("split_file", "splits.json"))
    stats = fit_feature_stats(groups["train"])
    ref = None
    if edge_weight == "admittance":
        z = torch.cat([impedance_magnitude(g.down_attr[g.parent_index >= 0], schema["edge_features"])
                       for g in groups["train"]])
        ref = float(z[z > 0].median())  # train-only reference impedance
    data = {}
    for split, graphs in groups.items():
        # Convert one graph at a time and drop the source, so peak memory stays ~1x.
        data[split] = []
        while graphs:
            data[split].append(to_pyg(graphs.pop(0), stats, keep_edge_attr, ref))
    return data, schema, ref




@torch.no_grad()
def mae(model, loader, device):
    """Pooled MAE in kW over all labeled buses in ``loader`` (used for early stopping on val)."""
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        pred = model(batch)[batch.label_mask]
        total += (pred - batch.y[batch.label_mask]).abs().sum().item()
        count += int(batch.label_mask.sum())
    return total / max(count, 1)


@torch.no_grad()
def predict(model, loader, device):
    """Predictions for every labeled bus, as (samples, nodes, y_pred, y_true) for ``write_predictions``."""
    model.eval()
    samples, nodes, preds, truth = [], [], [], []
    for batch in loader:
        out = model(batch.to(device)).cpu()
        batch = batch.cpu()
        for i in range(batch.num_graphs):
            lo, hi = int(batch.ptr[i]), int(batch.ptr[i + 1])
            labeled = torch.where(batch.label_mask[lo:hi])[0]
            samples += [batch.sample[i]] * len(labeled)
            nodes.append(labeled.numpy())
            preds.append(out[lo:hi][labeled].double().numpy())
            truth.append(batch.y[lo:hi][labeled].double().numpy())
    return samples, np.concatenate(nodes), np.concatenate(preds), np.concatenate(truth)


def main(argv=None):
    """Train one PyG baseline with early stopping on val MAE, then write predictions.csv.gz for the scorer."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=KINDS, required=True)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--loss", choices=["l1", "log_l1", "huber"], default="l1",
                        help="l1: MAE in kW (/100); log_l1: MAE on log1p(kW); huber: kW/100 with delta 1")
    parser.add_argument("--scheduler", choices=["none", "plateau"], default="none",
                        help="plateau: halve LR after 5 epochs without val improvement")
    parser.add_argument("--edge-weight", choices=["none", "admittance"], default="none",
                        help="GCN only: weight edges by 1/(1+|z|/median train |z|)")
    parser.add_argument("--device", default="cpu", help="cpu (default), mps, cuda or auto")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0 = torch default)")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--splits", help="Split file, e.g. configs/splits/holdout_GSO.json (default: release splits)")
    parser.add_argument("--out", help="Run directory (default runs/release/<model>_l<L>_h<H>_s<seed>)")
    args = parser.parse_args(argv)
    tag = f"_{Path(args.splits).stem}" if args.splits else ""
    out = Path(args.out or f"runs/release/{args.model}_l{args.layers}_h{args.hidden}{tag}_s{args.seed}")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; pass --out for a new run")
    out.mkdir(parents=True, exist_ok=True)
    if args.threads:
        torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)

    started = time.perf_counter()
    if args.edge_weight != "none" and args.model != "gcn":
        raise ValueError("--edge-weight applies to GCN only")
    data, schema, admittance_ref = load_dataset(args.dataset, USES_EDGE_ATTR[args.model], args.edge_weight, args.splits)
    print(f"loaded {({k: len(v) for k, v in data.items()})} graphs in {time.perf_counter() - started:.0f}s; device {device}", flush=True)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(data["train"], batch_size=args.batch_size, shuffle=True, generator=generator)
    eval_loaders = {k: DataLoader(v, batch_size=64) for k, v in data.items()}
    model = MPNN(args.model, len(schema["node_features"]), len(schema["edge_features"]),
                 args.hidden, args.layers, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5)
                 if args.scheduler == "plateau" else None)
    (out / "run.json").write_text(json.dumps({"args": vars(args), "device": str(device),
                                              "parameters": sum(p.numel() for p in model.parameters()),
                                              "admittance_ref_ohm": admittance_ref,
                                              "graphs": {k: len(v) for k, v in data.items()}}, indent=1))
    history, best, stale = [], float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        tick = time.perf_counter()
        model.train()
        total, count = 0.0, 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred, target = model(batch)[batch.label_mask], batch.y[batch.label_mask]
            loss = loss_fn(args.loss, pred, target, model.target_scale_kw)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += (pred.detach() - target).abs().sum().item()
            count += len(target)
        val = mae(model, eval_loaders["val"], device)
        if scheduler is not None:
            scheduler.step(val)
        row = {"epoch": epoch, "train_mae_kw": total / count, "val_mae_kw": val,
               "lr": optimizer.param_groups[0]["lr"], "seconds": time.perf_counter() - tick}
        history.append(row)
        (out / "history.json").write_text(json.dumps(history, indent=1))
        flag = ""
        if val < best:
            best, stale, flag = val, 0, " *"
            torch.save({"model_config": model.config, "model_state": model.state_dict(), "epoch": epoch}, out / "best.pt")
        else:
            stale += 1
        print(f"epoch {epoch:3d}  train MAE {row['train_mae_kw']:8.2f}  val MAE {val:8.2f} kW  ({row['seconds']:.1f}s){flag}", flush=True)
        if stale >= args.patience:
            print(f"early stop: {stale} epochs without val improvement", flush=True)
            break
    checkpoint = torch.load(out / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    rows = [predict(model, loader, device) for loader in eval_loaders.values()]
    merged = (sum((r[0] for r in rows), []), *(np.concatenate([r[i] for r in rows]) for i in (1, 2, 3)))
    write_predictions(out / "predictions.csv.gz", *merged)
    summary = {"best_epoch": checkpoint["epoch"], "best_val_mae_kw": best, "epochs_run": len(history),
               "seconds": time.perf_counter() - started}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), f"\npredictions: {out / 'predictions.csv.gz'}", flush=True)


if __name__ == "__main__":
    main()
