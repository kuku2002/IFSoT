"""PyTorch HGDC on IFSoT's STRING PPI and multi-omics.

Architecture follows NWPU-903PR/HGDC: linear lift, three GCN hops on the
original graph and a PPR auxiliary graph, then a layer-wise weighted
readout. The optimizer updates the convolution weights along with the other parameters.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from torch_geometric.transforms import GDC
from torch_geometric.utils import dropout_edge

from ifsot.dataset import load_dataset
from ifsot.metrics import auroc_auprc, macro_by_term_count, mean_std
from ifsot.utils import settings

_hgdc = settings("baselines")["hgdc"]
HIDDEN = _hgdc["hidden"]
DROPOUT = _hgdc["dropout"]
EDGE_DROP = _hgdc["edge_drop"]
PPR_ALPHA = _hgdc["ppr_alpha"]
PPR_EPS = _hgdc["ppr_eps"]


@dataclass
class HGDCGraphs:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_index_aux: torch.Tensor

    def to(self, device: torch.device) -> "HGDCGraphs":
        return HGDCGraphs(
            self.x.to(device),
            self.edge_index.to(device),
            self.edge_index_aux.to(device),
        )


class HGDC(nn.Module):
    def __init__(
        self, n_omics: int, hidden: int = HIDDEN, weights=(0.95, 0.90, 0.15, 0.10)
    ):
        super().__init__()
        self.linear1 = nn.Linear(n_omics, hidden)
        self.conv_k1_1 = GCNConv(hidden, hidden, add_self_loops=False)
        self.conv_k2_1 = GCNConv(2 * hidden, hidden, add_self_loops=False)
        self.conv_k3_1 = GCNConv(2 * hidden, hidden, add_self_loops=False)
        self.conv_k1_2 = GCNConv(hidden, hidden, add_self_loops=False)
        self.conv_k2_2 = GCNConv(2 * hidden, hidden, add_self_loops=False)
        self.conv_k3_2 = GCNConv(2 * hidden, hidden, add_self_loops=False)
        self.linear_r0 = nn.Linear(hidden, 1)
        self.linear_r1 = nn.Linear(2 * hidden, 1)
        self.linear_r2 = nn.Linear(2 * hidden, 1)
        self.linear_r3 = nn.Linear(2 * hidden, 1)
        self.weight_r0 = nn.Parameter(torch.tensor([weights[0]]))
        self.weight_r1 = nn.Parameter(torch.tensor([weights[1]]))
        self.weight_r2 = nn.Parameter(torch.tensor([weights[2]]))
        self.weight_r3 = nn.Parameter(torch.tensor([weights[3]]))

    def forward(self, graphs: HGDCGraphs) -> torch.Tensor:
        x = graphs.x
        edge_index_1, _ = dropout_edge(
            graphs.edge_index,
            p=EDGE_DROP,
            force_undirected=True,
            training=self.training,
        )
        edge_index_2, _ = dropout_edge(
            graphs.edge_index_aux,
            p=EDGE_DROP,
            force_undirected=True,
            training=self.training,
        )
        x = F.dropout(x, p=DROPOUT, training=self.training)
        r0 = torch.relu(self.linear1(x))
        r1 = torch.cat(
            (self.conv_k1_1(r0, edge_index_1), self.conv_k1_2(r0, edge_index_2)), 1
        )
        r2 = torch.cat(
            (self.conv_k2_1(r1, edge_index_1), self.conv_k2_2(r1, edge_index_2)), 1
        )
        r3 = torch.cat(
            (self.conv_k3_1(r2, edge_index_1), self.conv_k3_2(r2, edge_index_2)), 1
        )
        res0 = self.linear_r0(F.dropout(r0, p=DROPOUT, training=self.training))
        res1 = self.linear_r1(F.dropout(r1, p=DROPOUT, training=self.training))
        res2 = self.linear_r2(F.dropout(r2, p=DROPOUT, training=self.training))
        res3 = self.linear_r3(F.dropout(r3, p=DROPOUT, training=self.training))
        return (
            res0 * self.weight_r0
            + res1 * self.weight_r1
            + res2 * self.weight_r2
            + res3 * self.weight_r3
        )


def ppr_auxiliary(
    edge_index: torch.Tensor,
    n_nodes: int,
    *,
    alpha: float = PPR_ALPHA,
    eps: float = PPR_EPS,
    avg_degree: float | None = None,
) -> torch.Tensor:
    if avg_degree is None:
        avg_degree = edge_index.size(1) / max(n_nodes, 1)
    avg_degree = max(1, int(round(avg_degree)))
    data = Data(
        x=torch.ones(n_nodes, 1), edge_index=edge_index.cpu(), num_nodes=n_nodes
    )
    transform = GDC(
        self_loop_weight=None,
        normalization_in="sym",
        normalization_out="col",
        diffusion_kwargs={"method": "ppr", "alpha": alpha, "eps": eps},
        sparsification_kwargs={"method": "threshold", "avg_degree": avg_degree},
        exact=True,
    )
    return transform(data).edge_index


ROOT = Path(__file__).resolve().parents[1]


LR = _hgdc["lr"]
WEIGHT_DECAY = _hgdc["weight_decay"]
EPOCHS = _hgdc["epochs"]
PATIENCE = _hgdc["patience"]
ROUNDS = _hgdc["rounds"]
FOLDS = _hgdc["folds"]
BASE_SEED = _hgdc["base_seed"]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_optimizer(model: HGDC) -> torch.optim.Adam:
    decay = []
    convs = []
    gates = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("weight_r"):
            gates.append(param)
        elif name.startswith("conv_"):
            convs.append(param)
        else:
            decay.append(param)
    return torch.optim.Adam(
        [
            {"params": decay, "lr": LR, "weight_decay": WEIGHT_DECAY},
            {"params": convs, "lr": LR, "weight_decay": 0.0},
            {"params": gates, "lr": LR * 0.1, "weight_decay": 0.0},
        ]
    )


def train_epoch(model, graphs, train_idx, labels, criterion, optimizer) -> float:
    model.train()
    optimizer.zero_grad()
    logits = model(graphs).squeeze(-1)
    loss = criterion(logits[train_idx], labels[train_idx])
    loss.backward()
    optimizer.step()
    return float(loss)


@torch.no_grad()
def evaluate(model, graphs, indices, labels):
    model.eval()
    logits = model(graphs).squeeze(-1)[indices]
    y_score = torch.sigmoid(logits).cpu().numpy()
    y_true = labels[indices].cpu().numpy()
    auroc, auprc = auroc_auprc(y_true, y_score)
    return auroc, auprc, indices.detach().cpu().numpy(), y_true, y_score


def run(
    epochs: int, rounds: int, folds: int, device: torch.device, out_dir: Path
) -> None:
    data = load_dataset()
    scaler = StandardScaler()
    features = scaler.fit_transform(data.graphs.multiomics.numpy())
    edge_index = data.graphs.ppi_edge_index
    print("building PPR auxiliary graph...", flush=True)
    edge_aux = ppr_auxiliary(edge_index, features.shape[0])
    print(
        f"ppi_edges={edge_index.size(1)} ppr_edges={edge_aux.size(1)} "
        f"avg_degree={edge_index.size(1) / features.shape[0]:.1f}",
        flush=True,
    )
    graphs = HGDCGraphs(
        x=torch.tensor(features, dtype=torch.float32),
        edge_index=edge_index,
        edge_index_aux=edge_aux,
    ).to(device)
    labels = data.labels.to(device)
    labeled = data.labeled_indices()
    y = data.labels[labeled].numpy()
    term_counts_all = data.masks.sum(dim=1).numpy()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    epoch_rows = []
    criterion = nn.BCEWithLogitsLoss()

    for repeat in range(1, rounds + 1):
        seed = BASE_SEED + repeat - 1
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        for fold, (train_pos, val_pos) in enumerate(
            splitter.split(labeled, y), start=1
        ):
            train_idx = torch.tensor(
                [labeled[i] for i in train_pos],
                dtype=torch.long,
                device=device,
            )
            val_idx = torch.tensor(
                [labeled[i] for i in val_pos],
                dtype=torch.long,
                device=device,
            )
            train_seed = seed + fold
            set_seed(train_seed)
            model = HGDC(graphs.x.size(1), hidden=HIDDEN).to(device)
            optimizer = make_optimizer(model)
            print(
                f"round {repeat}/{rounds} fold {fold}/{folds} seed={train_seed}",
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
                    model, graphs, train_idx, labels, criterion, optimizer
                )
                auroc, auprc, gene_idx, y_val, scores = evaluate(
                    model,
                    graphs,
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
                    f"  epoch {epoch:03d} loss={loss:.4f} "
                    f"AUROC={auroc:.4f} AUPRC={auprc:.4f} best@{best['epoch']:03d} "
                    f"AUROC={best['auroc']:.4f} AUPRC={best['auprc']:.4f}",
                    flush=True,
                )
                if epoch - best["epoch"] >= PATIENCE:
                    print(f"  early stop at epoch {epoch:03d}", flush=True)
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
        "model": "hgdc",
        "hidden": HIDDEN,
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
        description="Train HGDC on the IFSoT 10x5 protocol"
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--folds", type=int, default=FOLDS)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=ROOT / "results" / "hgdc-10x5CV"
    )
    args = parser.parse_args()
    run(args.epochs, args.rounds, args.folds, torch.device(args.device), args.out_dir)


if __name__ == "__main__":
    main()
