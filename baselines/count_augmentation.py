#!/usr/bin/env python3
"""Main-experiment splits with GO annotation count added as one feature.

Trains MLP, XGBoost, and PPI-only ME, each with and without the count,
on the same 10×5 folds as IFSoT. Does not overwrite the main result directories.
MLP and XGBoost without the count are retrained here because the multi-omics-only comparison included
additional genes outside the STRING network.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.tabular import fit_mlp, fit_xgb  # noqa: E402
from ifsot.dataset import OmicsGraphs, load_dataset  # noqa: E402
from ifsot.metrics import macro_by_term_count  # noqa: E402
from ifsot.model import IFSoT  # noqa: E402
from ifsot.training import (  # noqa: E402
    BASE_SEED,
    BATCH_SIZE,
    EPOCHS,
    FOLDS,
    PATIENCE,
    ROUNDS,
    bce_loss,
    evaluate,
    set_seed,
    train_epoch,
)

OUT_DIR = ROOT / "results" / "count_augmentation"
METRICS = OUT_DIR / "fold_metrics.tsv"
COLUMNS = [
    "key",
    "label",
    "repeat",
    "fold",
    "split_seed",
    "train_seed",
    "best_epoch",
    "auroc",
    "auprc",
    "macro_auroc",
    "macro_auprc",
    "n_bins_valid",
]


def _done(key: str) -> set[tuple[int, int]]:
    if not METRICS.is_file():
        return set()
    frame = pd.read_csv(METRICS, sep="\t")
    picked = frame[frame["key"] == key]
    return set(zip(picked["repeat"].astype(int), picked["fold"].astype(int)))


def _append(row: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([row], columns=COLUMNS)
    frame.to_csv(METRICS, sep="\t", index=False, mode="a", header=not METRICS.is_file())


def _macro(y, scores, counts) -> dict:
    return macro_by_term_count(y, scores, counts, min_bin_size=8)


def _graphs_with_count(data, device: torch.device) -> OmicsGraphs:
    counts = data.masks.sum(dim=1).to(dtype=data.graphs.multiomics.dtype).unsqueeze(1)
    scale = counts.std().clamp(min=1e-6)
    z = (counts - counts.mean()) / scale
    omics = torch.cat([data.graphs.multiomics, z], dim=1)
    graphs = OmicsGraphs(
        omics,
        data.graphs.ppi_edge_index,
        data.graphs.go_index,
        data.graphs.term_edge_index,
        data.graphs.n_terms,
    )
    return graphs.to(device)


def train_tabular(data, device: torch.device) -> None:
    labeled = np.asarray(data.labeled_indices())
    y = data.labels[labeled].numpy()
    omics = data.graphs.multiomics[labeled].numpy().astype(np.float32)
    counts_all = data.masks.sum(dim=1).numpy().astype(np.float32)
    counts = counts_all[labeled]
    x_count = np.concatenate([omics, counts[:, None]], axis=1)
    missing = int(np.all(omics == 0, axis=1).sum())
    print(
        f"tabular labeled={len(labeled)} positive={int((y > 0.5).sum())} "
        f"zero_omics={missing} features={omics.shape[1]}",
        flush=True,
    )
    specs = (
        ("mlp", "MLP", omics, True),
        ("mlp_count", "MLP + count", x_count, True),
        ("xgb", "XGBoost", omics, False),
        ("xgb_count", "XGBoost + count", x_count, False),
    )
    pending = [
        (key, label, x, scale)
        for key, label, x, scale in specs
        if len(_done(key)) < ROUNDS * FOLDS
    ]
    if not pending:
        print("tabular models already complete", flush=True)
        return
    for repeat in range(1, ROUNDS + 1):
        seed = BASE_SEED + repeat - 1
        splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        for fold, (train_pos, val_pos) in enumerate(
            splitter.split(labeled, y), start=1
        ):
            train_seed = seed + fold
            y_train, y_val = y[train_pos], y[val_pos]
            counts_val = counts[val_pos]
            for key, label, x, scale in pending:
                if (repeat, fold) in _done(key):
                    continue
                x_train, x_val = x[train_pos], x[val_pos]
                if scale:
                    scaler = StandardScaler()
                    x_train = scaler.fit_transform(x_train)
                    x_val = scaler.transform(x_val)
                print(f"{key} round {repeat} fold {fold}", flush=True)
                if key.startswith("mlp"):
                    scores = fit_mlp(x_train, y_train, x_val, y_val, device, train_seed)
                    epoch = -1
                else:
                    scores = fit_xgb(x_train, y_train, x_val, train_seed)
                    epoch = 200
                macro = _macro(y_val, scores, counts_val)
                from ifsot.metrics import auroc_auprc

                auroc, auprc = auroc_auprc(y_val, scores)
                _append(
                    {
                        "key": key,
                        "label": label,
                        "repeat": repeat,
                        "fold": fold,
                        "split_seed": seed,
                        "train_seed": train_seed,
                        "best_epoch": epoch,
                        "auroc": auroc,
                        "auprc": auprc,
                        "macro_auroc": macro["macro_auroc"],
                        "macro_auprc": macro["macro_auprc"],
                        "n_bins_valid": macro["n_bins_valid"],
                    }
                )


def train_ppi_count(data, device: torch.device) -> None:
    key = "ppi_only_count"
    if len(_done(key)) >= ROUNDS * FOLDS:
        print("ppi_only_count already complete", flush=True)
        return
    labeled = data.labeled_indices()
    y = data.labels[labeled].numpy()
    graphs = _graphs_with_count(data, device)
    counts_all = data.masks.sum(dim=1).numpy()
    for repeat in range(1, ROUNDS + 1):
        seed = BASE_SEED + repeat - 1
        splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        for fold, (train_pos, val_pos) in enumerate(
            splitter.split(labeled, y), start=1
        ):
            if (repeat, fold) in _done(key):
                continue
            train_ids = [labeled[i] for i in train_pos]
            val_ids = [labeled[i] for i in val_pos]
            train_seed = seed + fold
            set_seed(train_seed)
            model = IFSoT(
                data.embeddings,
                data.sequences.size(1),
                n_omics=graphs.multiomics.size(1),
                n_terms=graphs.n_terms,
                variant="ppi_only",
            ).to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=1e-3, weight_decay=1e-3
            )
            y_train = data.labels[train_ids].numpy()
            criterion = bce_loss(y_train, device)
            train_loader = data.loader(train_ids, batch_size=BATCH_SIZE, shuffle=True)
            val_loader = data.loader(val_ids, batch_size=BATCH_SIZE, shuffle=False)
            print(
                f"ppi_only_count round {repeat}/{ROUNDS} fold {fold}/{FOLDS} seed={train_seed}",
                flush=True,
            )
            best = {
                "epoch": 0,
                "auroc": -1.0,
                "auprc": -1.0,
                "y": None,
                "scores": None,
                "genes": None,
            }
            for epoch in range(1, EPOCHS + 1):
                loss = train_epoch(
                    model, train_loader, criterion, optimizer, device, graphs
                )
                auroc, auprc, gene_idx, y_val, scores = evaluate(
                    model, val_loader, device, graphs
                )
                improved = auprc > best["auprc"] or (
                    auprc == best["auprc"] and auroc > best["auroc"]
                )
                if improved:
                    best = {
                        "epoch": epoch,
                        "auroc": auroc,
                        "auprc": auprc,
                        "y": y_val,
                        "scores": scores,
                        "genes": gene_idx,
                    }
                if epoch == 1 or epoch % 5 == 0 or epoch - best["epoch"] >= PATIENCE:
                    print(
                        f"  epoch {epoch:02d} loss={loss:.4f} AUPRC={auprc:.4f} best@{best['epoch']:02d}",
                        flush=True,
                    )
                if epoch - best["epoch"] >= PATIENCE:
                    break
            macro = _macro(best["y"], best["scores"], counts_all[best["genes"]])
            fold_dir = (
                OUT_DIR
                / "ppi_only_count"
                / f"round_{repeat:02d}_seed_{seed}"
                / f"fold_{fold:02d}"
            )
            fold_dir.mkdir(parents=True, exist_ok=True)
            _append(
                {
                    "key": key,
                    "label": "PPI-only ME + count",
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
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--only", choices=("all", "tabular", "ppi"), default="all")
    args = parser.parse_args()
    device = torch.device(args.device)
    data = load_dataset()
    if args.only in {"all", "tabular"}:
        train_tabular(data, device)
    if args.only in {"all", "ppi"}:
        train_ppi_count(data, device)
    if METRICS.is_file():
        frame = pd.read_csv(METRICS, sep="\t")
        print(
            frame.groupby("key")[["auroc", "auprc", "macro_auroc"]].mean().to_string(),
            flush=True,
        )


if __name__ == "__main__":
    main()
