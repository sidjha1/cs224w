"""Train SweepGNN on masked node labels; imports never start a training run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.utils.data import DataLoader

from ..common import read_json, write_json
from .data import collate_trees, fit_feature_stats, load_splits
from .model import SweepGNN, load_checkpoint


class RegressionMetrics:
    """Accumulate over valid nodes, rather than averaging batch/feeder averages."""

    def __init__(self, requests):
        self.count = 0
        self.absolute_error = 0.0
        self.squared_error = 0.0
        self.requests = {float(r): {"approvals": 0, "false_approvals": 0} for r in requests}

    @torch.no_grad()
    def update(self, prediction, target):
        """Add one batch of labeled-node predictions and targets (kW) to the running sums."""
        error = prediction.detach() - target
        self.count += target.numel()
        self.absolute_error += error.abs().sum().item()
        self.squared_error += error.square().sum().item()
        for request, counts in self.requests.items():
            approved = prediction.detach() >= request
            counts["approvals"] += int(approved.sum())
            counts["false_approvals"] += int((approved & (target < request)).sum())

    def compute(self):
        """Pooled MAE/RMSE over every labeled node seen, and false-approval rates per PV request size.

        A false approval is predicted HC >= request while the true HC < request (an unsafe "yes").
        Returns None if no nodes were added.
        """
        if not self.count:
            return None
        return {
            "labeled_nodes": self.count,
            "mae_kw": self.absolute_error / self.count,
            "rmse_kw": (self.squared_error / self.count) ** 0.5,
            "pv_requests": {str(request): {
                **counts,
                "false_approval_rate": counts["false_approvals"] / counts["approvals"] if counts["approvals"] else None,
            } for request, counts in self.requests.items()},
        }


def choose_device(name):
    """``torch.device`` for "cpu", "cuda", "mps", or "auto" (cuda, then mps, then cpu)."""
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    return torch.device(name)


LOSSES = ("l1", "log_l1", "huber")


def loss_fn(name, pred, target, scale):
    """Training objective, shared by SweepGNN and the PyG baselines.

    l1: MAE in kW / scale. log_l1: MAE on log1p(kW), i.e. relative error, robust to the >= 1 MW tail.
    huber: Huber on kW / scale with delta 1 (quadratic below `scale` kW).
    """
    if name == "l1":
        return nn.functional.l1_loss(pred, target) / scale
    if name == "log_l1":
        return nn.functional.l1_loss(torch.log1p(pred), torch.log1p(target))
    if name == "huber":
        return nn.functional.huber_loss(pred / scale, target / scale, delta=1.0)
    raise ValueError(f"loss must be one of {LOSSES}, got {name!r}")


def train_epoch(model, loader, optimizer, device, requests, gradient_clip_norm, loss="l1"):
    """One pass over the training loader; returns the training metrics of the epoch.

    Only labeled buses (``label_mask``) enter the loss. Gradients are clipped to
    ``gradient_clip_norm``, and a non-finite loss or gradient stops the run instead of
    silently corrupting the weights.
    """
    model.train()
    metrics = RegressionMetrics(requests)
    for graph in loader:
        graph = graph.to(device)
        if not graph.label_mask.any():
            continue
        optimizer.zero_grad(set_to_none=True)
        prediction = model(graph)
        selected = prediction[graph.label_mask]
        target = graph.y[graph.label_mask]
        # A fixed positive scale changes gradient magnitude, not the MAE optimum.
        objective = loss_fn(loss, selected, target, model.target_scale_kw)
        if not torch.isfinite(objective):
            raise FloatingPointError("Nonfinite training loss")
        objective.backward()
        nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm, error_if_nonfinite=True)
        optimizer.step()
        metrics.update(selected, target)
    return metrics.compute()


@torch.no_grad()
def evaluate(model, loader, device, requests):
    """Metrics of ``model`` on every labeled bus in ``loader`` (eval mode, no gradients)."""
    model.eval()
    metrics = RegressionMetrics(requests)
    for graph in loader:
        graph = graph.to(device)
        if graph.label_mask.any():
            prediction = model(graph)
            metrics.update(prediction[graph.label_mask], graph.y[graph.label_mask])
    return metrics.compute()


def save_checkpoint(path, *, model, optimizer, epoch, config, schema, records, metrics):
    """Write weights, optimizer state, config, feature schema and data provenance atomically.

    The file is written to a temporary name and renamed, so an interrupted run never leaves a
    truncated checkpoint. ``model_config`` + ``model_state`` are enough to rebuild the model
    (see ``model.load_checkpoint``).
    """
    temporary = path.with_suffix(".pt.tmp")
    torch.save({
        "model_config": model.config, "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(), "epoch": epoch,
        "training_config": config, "feature_schema": schema,
        "graphs": records, "metrics": metrics,
    }, temporary)
    temporary.replace(path)


def parse_overrides(pairs):
    """--set key=value pairs; values are JSON when possible (32, 0.1, true, "up")."""
    out = {}
    for pair in pairs or []:
        key, _, value = pair.partition("=")
        if not key or not _:
            raise ValueError(f"--set expects key=value, got {pair!r}")
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out


ABLATION_DEFAULTS = {"sweeps": "both", "edge_features": True, "aggregation": "sum", "loss": "l1"}


def load_config(path, output_dir=None, split_file=None, overrides=None):
    """Read a training config JSON, apply ``--set`` overrides, resolve paths and validate values.

    Paths in the file are relative to the file. ``split_file`` (e.g. a region holdout) and
    ``output_dir`` given on the command line are relative to the current directory and win.
    Missing ablation keys default to the full model (``ABLATION_DEFAULTS``).
    """
    path = Path(path).resolve()
    config = {**ABLATION_DEFAULTS, **read_json(path), **(overrides or {})}
    config["graphs"] = [str((path.parent / value).resolve()) for value in config["graphs"]]
    # --split-file (relative to the current directory) overrides, e.g. a region holdout.
    config["split_file"] = str(Path(split_file).resolve() if split_file else (path.parent / config["split_file"]).resolve())
    config["output_dir"] = str(Path(output_dir).resolve() if output_dir else (path.parent / config["output_dir"]).resolve())
    for key in ("epochs", "batch_size", "hidden_dim"):
        if not isinstance(config[key], int) or isinstance(config[key], bool) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if config["learning_rate"] <= 0 or config["weight_decay"] < 0 or config["gradient_clip_norm"] <= 0:
        raise ValueError("Invalid optimizer settings")
    if config["patience"] is not None and (not isinstance(config["patience"], int) or config["patience"] <= 0):
        raise ValueError("patience must be null or a positive integer")
    if config["loss"] not in LOSSES:
        raise ValueError(f"loss must be one of {LOSSES}")
    if not config["pv_request_sizes_kw"] or any(request <= 0 for request in config["pv_request_sizes_kw"]):
        raise ValueError("PV request sizes must be positive")
    return config


def train(config):
    """Train SweepGNN with early stopping on val MAE; return the final metrics of the best checkpoint.

    Writes run.json (config, data provenance), history.json, best.pt / last.pt, summary.json and
    predictions.csv.gz for the shared scorer into ``config["output_dir"]``, which must be empty.
    Test data is evaluated once, after the checkpoint has been chosen on validation.
    No dataset generation or simulation happens here.
    """
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
    device = choose_device(config["device"])
    groups, schema, records = load_splits(config["graphs"], config["split_file"])
    output = Path(config["output_dir"])
    # Keep separate experiments reviewable instead of overwriting prior weights.
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {output}. Choose --output-dir for a new run.")
    model = SweepGNN(node_dim=len(schema["node_features"]), edge_dim=len(schema["edge_features"]),
                     hidden_dim=config["hidden_dim"], dropout=config["dropout"],
                     target_scale_kw=config["target_scale_kw"], sweeps=config["sweeps"],
                     edge_features=config["edge_features"], aggregation=config["aggregation"])
    model.set_feature_stats(fit_feature_stats(groups["train"]))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    generator = torch.Generator().manual_seed(config["seed"])
    loaders = {split: DataLoader(graphs, batch_size=config["batch_size"],
                                shuffle=split == "train", collate_fn=collate_trees,
                                generator=generator if split == "train" else None)
               for split, graphs in groups.items() if graphs}
    has_validation = "val" in loaders
    manifest = {"config": config, "device": str(device), "torch_version": str(torch.__version__),
                "feature_schema": schema, "graphs": records,
                "counts": {split: {"graphs": len(graphs), "feeders": len({g.feeder_id for g in graphs}),
                                   "labeled_nodes": sum(int(g.label_mask.sum()) for g in graphs)}
                           for split, graphs in groups.items()},
                "false_approval_definition": "predicted HC >= request but conservative HC label < request; denominator = all approvals",
                "seed_note": "Seeds control initialization and data order; device kernels may remain nondeterministic."}
    write_json(output / "run.json", manifest)
    print(f"Device: {device}; {manifest['counts']}", flush=True)
    if not has_validation:
        print("No validation feeders: early stopping and best-model selection are disabled.", flush=True)
    history, best_mae, stale_epochs = [], float("inf"), 0
    started = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        epoch_start = time.perf_counter()
        train_metrics = train_epoch(model, loaders["train"], optimizer, device,
                                    config["pv_request_sizes_kw"], config["gradient_clip_norm"], config["loss"])
        val_metrics = evaluate(model, loaders["val"], device, config["pv_request_sizes_kw"]) if has_validation else None
        row = {"epoch": epoch, "train": train_metrics, "val": val_metrics,
               "elapsed_seconds": time.perf_counter() - epoch_start}
        history.append(row)
        checkpoint_args = dict(model=model, optimizer=optimizer, epoch=epoch, config=config,
                               schema=schema, records=records, metrics=row)
        save_checkpoint(output / "last.pt", **checkpoint_args)
        if has_validation:
            if val_metrics["mae_kw"] < best_mae:
                best_mae, stale_epochs = val_metrics["mae_kw"], 0
                save_checkpoint(output / "best.pt", **checkpoint_args)
            else:
                stale_epochs += 1
        write_json(output / "history.json", history)
        val_text = f" val MAE={val_metrics['mae_kw']:.3f} kW" if has_validation else ""
        print(f"Epoch {epoch}: train MAE={train_metrics['mae_kw']:.3f} kW{val_text}", flush=True)
        if has_validation and config["patience"] is not None and stale_epochs >= config["patience"]:
            print(f"Early stopping after {stale_epochs} epochs without validation improvement.", flush=True)
            break
    chosen = output / ("best.pt" if has_validation else "last.pt")
    model, checkpoint = load_checkpoint(chosen, device)
    # Held-out test data is evaluated only once, after selecting the checkpoint.
    final = {split: evaluate(model, loader, device, config["pv_request_sizes_kw"])
             for split, loader in loaders.items()}
    result = {"selected_checkpoint": str(chosen), "selected_epoch": checkpoint["epoch"],
              "epochs_completed": len(history), "elapsed_seconds": time.perf_counter() - started,
              "metrics": final}
    write_json(output / "summary.json", result)
    # Shared format for solar_hc.learning.evaluate (ignored for non-corpus data).
    try:
        from .evaluate import predict_tree_model, write_predictions
        everything = [graph for graphs in groups.values() for graph in graphs]
        rows = predict_tree_model(model, everything, device, config["batch_size"])
        write_predictions(output / "predictions.csv.gz", *rows)
        print(f"Predictions: {output / 'predictions.csv.gz'}", flush=True)
    except ValueError as error:
        print(f"Skipped shared predictions file: {error}", flush=True)
    return result


def main():
    """Command line: train SweepGNN from a config file, e.g. ``--config <corpus>/training_config.json``."""
    parser = argparse.ArgumentParser(description="Train SweepGNN on curated feeder snapshots")
    parser.add_argument("--config", default="configs/sweepgnn.json")
    parser.add_argument("--output-dir", help="New experiment directory, relative to the current directory")
    parser.add_argument("--split-file", help="Override the config's splits, e.g. configs/splits/holdout_GSO.json")
    parser.add_argument("--set", action="append", metavar="KEY=VALUE",
                        help="Override a config value, repeatable: --set batch_size=32 --set sweeps=up "
                             "--set edge_features=false --set aggregation=mean --set hidden_dim=128 --set seed=1 "
                             "--set device=cpu")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0 = torch default)")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    print(json.dumps(train(load_config(args.config, args.output_dir, args.split_file, parse_overrides(args.set))), indent=2))


if __name__ == "__main__":
    main()
