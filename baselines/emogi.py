"""PyTorch EMOGI: Kipf GCN on PPI + multi-omics, paper pan-cancer widths.

Official code is TensorFlow 1 + tkipf/gcn. This matches the published
architecture on IFSoT's gene universe: two hidden GCN layers (300, 100)
then a 1-d readout, dropout before every convolution, no bias.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from torch_geometric.nn import GCNConv

from ifsot.dataset import load_dataset
from ifsot.metrics import auroc_auprc, macro_by_term_count, mean_std
from ifsot.utils import settings

_emogi = settings("baselines")["emogi"]
HIDDEN = tuple(_emogi["hidden"])
DROPOUT = _emogi["dropout"]


class EMOGI(nn.Module):
    def __init__(
        self, n_omics: int, hidden: tuple[int, ...] = HIDDEN, dropout: float = DROPOUT
    ):
        super().__init__()
        if not hidden:
            raise ValueError("EMOGI needs at least one hidden GCN layer")
        dims = [n_omics, *hidden, 1]
        self.convs = nn.ModuleList(
            GCNConv(
                dims[i], dims[i + 1], bias=False, add_self_loops=True, normalize=True
            )
            for i in range(len(dims) - 1)
        )
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for i, conv in enumerate(self.convs):
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
        return x


ROOT = Path(__file__).resolve().parents[1]


LR = _emogi["lr"]
WEIGHT_DECAY = _emogi["weight_decay"]
POS_WEIGHT = _emogi["pos_weight"]
EPOCHS = _emogi["epochs"]
PATIENCE = _emogi["patience"]
ROUNDS = _emogi["rounds"]
FOLDS = _emogi["folds"]
BASE_SEED = _emogi["base_seed"]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_optimizer(model: EMOGI) -> torch.optim.Optimizer:
    first = list(model.convs[0].parameters())
    rest = [p for conv in model.convs[1:] for p in conv.parameters()]
    return torch.optim.Adam(
        [
            {"params": first, "weight_decay": WEIGHT_DECAY},
            {"params": rest, "weight_decay": 0.0},
        ],
        lr=LR,
    )


def train_epoch(model, x, edge_index, train_idx, labels, criterion, optimizer) -> float:
    model.train()
    optimizer.zero_grad()
    logits = model(x, edge_index).squeeze(-1)
    loss = criterion(logits[train_idx], labels[train_idx])
    loss.backward()
    optimizer.step()
    return float(loss)


@torch.no_grad()
def evaluate(model, x, edge_index, indices, labels):
    model.eval()
    logits = model(x, edge_index).squeeze(-1)[indices]
    y_score = torch.sigmoid(logits).cpu().numpy()
    y_true = labels[indices].cpu().numpy()
    auroc, auprc = auroc_auprc(y_true, y_score)
    return auroc, auprc, indices.detach().cpu().numpy(), y_true, y_score


def run(
    epochs: int, rounds: int, folds: int, device: torch.device, out_dir: Path
) -> None:
    data = load_dataset()
    x = data.graphs.multiomics.to(device)
    edge_index = data.graphs.ppi_edge_index.to(device)
    labels = data.labels.to(device)
    labeled = data.labeled_indices()
    y = data.labels[labeled].numpy()
    term_counts_all = data.masks.sum(dim=1).numpy()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    epoch_rows = []
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(POS_WEIGHT, dtype=torch.float32, device=device),
    )

    for repeat in range(1, rounds + 1):
        seed = BASE_SEED + repeat - 1
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        for fold, (train_pos, val_pos) in enumerate(
            splitter.split(labeled, y), start=1
        ):
            train_idx = torch.tensor(
                [labeled[i] for i in train_pos], dtype=torch.long, device=device
            )
            val_idx = torch.tensor(
                [labeled[i] for i in val_pos], dtype=torch.long, device=device
            )
            train_seed = seed + fold
            set_seed(train_seed)
            model = EMOGI(x.size(1), hidden=HIDDEN, dropout=DROPOUT).to(device)
            optimizer = make_optimizer(model)
            print(
                f"round {repeat}/{rounds} fold {fold}/{folds} "
                f"seed={train_seed} pos_weight={POS_WEIGHT:.1f}",
                flush=True,
            )
            best = {
                "epoch": 0,
                "auroc": -1.0,
                "auprc": -1.0,
                "state": None,
                "gene_idx": None,
                "y_val": None,
                "scores": None,
            }
            for epoch in range(1, epochs + 1):
                loss = train_epoch(
                    model,
                    x,
                    edge_index,
                    train_idx,
                    labels,
                    criterion,
                    optimizer,
                )
                auroc, auprc, gene_idx, y_val, scores = evaluate(
                    model,
                    x,
                    edge_index,
                    val_idx,
                    labels,
                )
                epoch_rows.append(
                    {
                        "repeat": repeat,
                        "fold": fold,
                        "split_seed": seed,
                        "epoch": epoch,
                        "loss": loss,
                        "auroc": auroc,
                        "auprc": auprc,
                    }
                )
                improved = auprc > best["auprc"] or (
                    auprc == best["auprc"] and auroc > best["auroc"]
                )
                if improved:
                    best = {
                        "epoch": epoch,
                        "auroc": auroc,
                        "auprc": auprc,
                        "state": {
                            key: value.detach().cpu().clone()
                            for key, value in model.state_dict().items()
                        },
                        "gene_idx": gene_idx,
                        "y_val": y_val,
                        "scores": scores,
                    }
                print(
                    f"  epoch {epoch:04d} loss={loss:.4f} "
                    f"AUROC={auroc:.4f} AUPRC={auprc:.4f} best@{best['epoch']:04d} "
                    f"AUROC={best['auroc']:.4f} AUPRC={best['auprc']:.4f}",
                    flush=True,
                )
                if epoch - best["epoch"] >= PATIENCE:
                    print(f"  early stop at epoch {epoch:04d}", flush=True)
                    break
            if best["state"] is None:
                raise RuntimeError("no validation checkpoint was stored")
            fold_dir = out_dir / f"round_{repeat:02d}_seed_{seed}" / f"fold_{fold:02d}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"state_dict": best["state"], "epoch": best["epoch"]},
                fold_dir / "model.pt",
            )
            pd.DataFrame(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "gene_idx": best["gene_idx"],
                    "gene": [data.genes[int(i)] for i in best["gene_idx"]],
                    "label": best["y_val"],
                    "score": best["scores"],
                    "go_count": term_counts_all[best["gene_idx"]],
                }
            ).to_csv(
                fold_dir / "validation_predictions.tsv",
                sep="\t",
                index=False,
                float_format="%.17g",
            )
            macro = macro_by_term_count(
                best["y_val"],
                best["scores"],
                term_counts_all[best["gene_idx"]],
            )
            rows.append(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "split_seed": seed,
                    "train_seed": train_seed,
                    "best_epoch": best["epoch"],
                    "auroc": best["auroc"],
                    "auprc": best["auprc"],
                    "macro_auroc": macro["macro_auroc"],
                    "macro_auprc": macro["macro_auprc"],
                    "n_bins_valid": macro["n_bins_valid"],
                }
            )

    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "fold_metrics.tsv", sep="\t", index=False)
    pd.DataFrame(epoch_rows).to_csv(
        out_dir / "epoch_metrics.tsv", sep="\t", index=False
    )
    auroc_mean, auroc_std = mean_std(frame["auroc"])
    auprc_mean, auprc_std = mean_std(frame["auprc"])
    summary = {
        "model": "emogi",
        "hidden": list(HIDDEN),
        "dropout": DROPOUT,
        "pos_weight": POS_WEIGHT,
        "rounds": rounds,
        "folds": folds,
        "epochs": epochs,
        "patience": PATIENCE,
        "n_models": len(rows),
        "auroc_mean": auroc_mean,
        "auroc_std": auroc_std,
        "auprc_mean": auprc_mean,
        "auprc_std": auprc_std,
        "macro_auroc_mean": float(frame["macro_auroc"].mean()),
        "macro_auroc_std": mean_std(frame["macro_auroc"])[1],
        "macro_auprc_mean": float(frame["macro_auprc"].mean()),
        "macro_auprc_std": mean_std(frame["macro_auprc"])[1],
        "macro_min_bin_size": 8,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"AUROC={auroc_mean:.4f}±{auroc_std:.4f} "
        f"AUPRC={auprc_mean:.4f}±{auprc_std:.4f} "
        f"macro AUROC={summary['macro_auroc_mean']:.4f}±{summary['macro_auroc_std']:.4f} "
        f"macro AUPRC={summary['macro_auprc_mean']:.4f}±{summary['macro_auprc_std']:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train EMOGI on the IFSoT 10x5 protocol",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--folds", type=int, default=FOLDS)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=ROOT / "results" / "emogi-10x5CV"
    )
    args = parser.parse_args()
    run(args.epochs, args.rounds, args.folds, torch.device(args.device), args.out_dir)


if __name__ == "__main__":
    main()
