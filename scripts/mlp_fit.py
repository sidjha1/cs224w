"""MLP on the 15 node features only (no tree information). Shared prediction format.

Features are signed-log transformed and standardized with train statistics; the target is
log1p(kW) with an L1 loss; early stopping on val L1. Writes
runs/release/mlp[_<splits>]_s<seed>/{predictions.csv.gz, model.pt, run.json}.

    .venv/bin/python scripts/mlp_fit.py --seed 0
    .venv/bin/python scripts/mlp_fit.py --seed 0 --splits-name holdout_GSO
"""
import argparse
import copy
import csv
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]


def main():
    """Parse flags, train the MLP with early stopping, and write predictions, weights and summary."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-name", default="release")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)

    z = np.load(REPO / "runs" / "features" / f"prepared_{args.splits_name}.npz", allow_pickle=False)
    X = z["X"][:, :15].astype(np.float64)          # node features only
    y, split, samples, s, node = z["y"], z["split"], z["samples"], z["s"], z["node"]
    print(f"dataset {z['dataset_id']}, splits {z['splits_name']}, {len(X)} rows")
    train, val = split == "train", split == "val"

    X = np.sign(X) * np.log1p(np.abs(X))  # signed log: tames heavy-tailed kW / ohm features
    mean, std = X[train].mean(0), X[train].std(0)
    std[std < 1e-6] = 1.0
    Xt = torch.from_numpy(((X - mean) / std).astype(np.float32))
    yt = torch.from_numpy(np.log1p(y).astype(np.float32))

    blocks, d = [], Xt.shape[1]
    for _ in range(args.layers):
        blocks += [nn.Linear(d, args.hidden), nn.ReLU()]
        d = args.hidden
    model = nn.Sequential(*blocks, nn.Linear(d, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    tr_idx = torch.from_numpy(np.where(train)[0])
    va_idx = torch.from_numpy(np.where(val)[0])

    def predict(idx):
        """Model output (log1p kW) for row indices `idx`, in chunks of 65536 rows, without gradients."""
        model.eval()
        with torch.no_grad():
            return torch.cat([model(Xt[idx[i:i + 65536]]).squeeze(1) for i in range(0, len(idx), 65536)])

    best, bad, best_state = float("inf"), 0, None
    start = time.time()
    for epoch in range(args.epochs):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx))]
        for i in range(0, len(perm), args.batch_size):
            b = perm[i:i + args.batch_size]
            opt.zero_grad()
            loss = (model(Xt[b]).squeeze(1) - yt[b]).abs().mean()
            loss.backward()
            opt.step()
        val_loss = (predict(va_idx) - yt[va_idx]).abs().mean().item()
        print(f"epoch {epoch + 1}: val L1 on log1p(kW) = {val_loss:.4f} ({time.time() - start:.0f}s)")
        if val_loss < best - 1e-5:
            best, bad, best_state = val_loss, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= args.patience:
                print("early stopping")
                break
    fit_seconds = time.time() - start
    model.load_state_dict(best_state)
    start = time.time()
    pred = np.clip(np.expm1(predict(torch.arange(len(Xt))).numpy().astype(np.float64)), 0, None)
    predict_seconds = time.time() - start

    tag = "mlp" + ("" if args.splits_name == "release" else f"_{args.splits_name}")
    out = Path(args.out) if args.out else REPO / "runs" / "release" / f"{tag}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "predictions.csv.gz", "wt", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample", "node", "y_pred", "y_true"])
        for i in range(len(pred)):
            writer.writerow([samples[s[i]], int(node[i]), f"{pred[i]:.6g}", f"{y[i]:.6g}"])
    torch.save(model.state_dict(), out / "model.pt")
    summary = dict(args=vars(args), best_val_log_l1=best, fit_seconds=fit_seconds,
                   predict_seconds_all_rows=predict_seconds, n_rows=int(len(pred)),
                   train_mae_kw=float(np.abs(pred - y)[train].mean()),
                   val_mae_kw=float(np.abs(pred - y)[val].mean()))
    (out / "run.json").write_text(json.dumps(summary, indent=2))
    print(f"train MAE {summary['train_mae_kw']:.2f} kW; val MAE {summary['val_mae_kw']:.2f} kW")
    print(f"wrote {len(pred)} predictions to {out / 'predictions.csv.gz'}")


if __name__ == "__main__":
    main()
