#!/usr/bin/env python3
"""Train IFSoT, an architectural variant, or a count-preserving control."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold

from ifsot.dataset import (
    apply_embed_null,
    apply_go_null,
    load_dataset,
)
from ifsot.metrics import auroc_auprc, macro_by_term_count, mean_std
from ifsot.model import IFSoT
from ifsot.utils import settings

_training = settings("ifsot")["training"]
LR = _training["lr"]
WEIGHT_DECAY = _training["weight_decay"]
BATCH_SIZE = _training["batch_size"]
EPOCHS = _training["epochs"]
PATIENCE = _training["patience"]
ROUNDS = _training["rounds"]
FOLDS = _training["folds"]
BASE_SEED = _training["base_seed"]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def bce_loss(labels: np.ndarray, device: torch.device) -> nn.BCEWithLogitsLoss:
    positive = float((labels > 0.5).sum())
    negative = float((labels <= 0.5).sum())
    if positive == 0:
        raise ValueError("training split has no positive labels")
    weight = torch.tensor(negative / positive, dtype=torch.float32, device=device)
    return nn.BCEWithLogitsLoss(pos_weight=weight)


def train_epoch(model, loader, criterion, optimizer, device, graphs) -> float:
    model.train()
    total = 0.0
    steps = 0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        optimizer.zero_grad()
        output = model(batch, graphs)
        logits = output["cancer"].squeeze(-1)
        loss = criterion(logits, batch["labels"])
        loss.backward()
        optimizer.step()
        total += float(loss)
        steps += 1
    if steps == 0:
        raise ValueError("training loader is empty")
    return total / steps


@torch.no_grad()
def evaluate(model, loader, device, graphs):
    model.eval()
    scores = []
    labels = []
    genes = []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        logits = model(batch, graphs)["cancer"].squeeze(-1)
        scores.append(torch.sigmoid(logits).cpu())
        labels.append(batch["labels"].cpu())
        genes.append(batch["gene_indices"].cpu())
    y_score = torch.cat(scores).numpy()
    y_true = torch.cat(labels).numpy()
    auroc, auprc = auroc_auprc(y_true, y_score)
    return auroc, auprc, torch.cat(genes).numpy(), y_true, y_score


def run(
    epochs: int,
    rounds: int,
    folds: int,
    device: torch.device,
    out_dir: Path,
    *,
    variant="full",
    control=None,
    mode=None,
    null_seed=None,
) -> None:
    data = load_dataset()
    if control == "go_null":
        data = apply_go_null(data, mode, seed=null_seed)
    elif control == "embed_null":
        data = apply_embed_null(data, mode, seed=null_seed)
    graphs = data.graphs.to(device)
    labeled = data.labeled_indices()
    y = data.labels[labeled].numpy()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    epoch_rows = []

    for repeat in range(1, rounds + 1):
        seed = BASE_SEED + repeat - 1
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        for fold, (train_pos, val_pos) in enumerate(
            splitter.split(labeled, y), start=1
        ):
            train_ids = [labeled[i] for i in train_pos]
            val_ids = [labeled[i] for i in val_pos]
            train_seed = seed + fold
            set_seed(train_seed)
            model = IFSoT(
                data.embeddings,
                data.sequences.size(1),
                n_omics=data.graphs.multiomics.size(1),
                n_terms=data.graphs.n_terms,
                variant=variant,
            ).to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
            )
            y_train = data.labels[train_ids].numpy()
            criterion = bce_loss(y_train, device)
            train_loader = data.loader(train_ids, batch_size=BATCH_SIZE, shuffle=True)
            val_loader = data.loader(val_ids, batch_size=BATCH_SIZE, shuffle=False)
            print(
                f"round {repeat}/{rounds} fold {fold}/{folds} "
                f"seed={train_seed} pos_weight={criterion.pos_weight.item():.4f}",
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
                    model, train_loader, criterion, optimizer, device, graphs
                )
                auroc, auprc, gene_idx, y_val, scores = evaluate(
                    model,
                    val_loader,
                    device,
                    graphs,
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
                    f"  epoch {epoch:02d} loss={loss:.4f} AUROC={auroc:.4f} "
                    f"AUPRC={auprc:.4f} best@{best['epoch']:02d} "
                    f"AUROC={best['auroc']:.4f} AUPRC={best['auprc']:.4f}",
                    flush=True,
                )
                if epoch - best["epoch"] >= PATIENCE:
                    print(f"  early stop at epoch {epoch:02d}", flush=True)
                    break
            if best["state"] is None:
                raise RuntimeError("no validation checkpoint was stored")
            model.load_state_dict(best["state"])
            term_counts = data.masks.sum(dim=1).numpy()[best["gene_idx"]]
            macro = macro_by_term_count(best["y_val"], best["scores"], term_counts)
            fold_dir = out_dir / f"round_{repeat:02d}_seed_{seed}" / f"fold_{fold:02d}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"state_dict": best["state"], "epoch": best["epoch"]},
                fold_dir / "model.pt",
            )
            predictions = pd.DataFrame(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "split_seed": seed,
                    "train_seed": train_seed,
                    "best_epoch": best["epoch"],
                    "gene_idx": best["gene_idx"],
                    "gene": [data.genes[int(i)] for i in best["gene_idx"]],
                    "label": np.asarray(best["y_val"], dtype=np.int64),
                    "score": best["scores"],
                    "go_count": term_counts,
                }
            )
            predictions.to_csv(
                fold_dir / "validation_predictions.tsv",
                sep="\t",
                index=False,
                float_format="%.17g",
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
        "model": "ifsot" if variant == "full" else f"ifsot_{variant}",
        "variant": variant,
        **({control: mode, f"{control}_seed": null_seed} if control else {}),
        "rounds": rounds,
        "folds": folds,
        "epochs": epochs,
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
