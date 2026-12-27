#!/usr/bin/env python3
"""Train omics-only tabular models on genes with omics, labels, and GO."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ifsot.dataset import DATA_DIR
from ifsot.metrics import auroc_auprc, macro_by_term_count, mean_std
from ifsot.utils import settings

_tabular = settings("baselines")["tabular"]
LR = _tabular["lr"]
WEIGHT_DECAY = _tabular["weight_decay"]
BATCH_SIZE = _tabular["batch_size"]
EPOCHS = _tabular["epochs"]
PATIENCE = _tabular["patience"]
ROUNDS = _tabular["rounds"]
FOLDS = _tabular["folds"]
BASE_SEED = _tabular["base_seed"]
MIN_BIN = _tabular["min_bin"]
DROP = _tabular["drop"]

CACHE = ROOT / "analysis" / "cache"
MODELS = (
    {"key": "mlp", "label": "MLP"},
    {"key": "rf", "label": "Random Forest"},
    {"key": "xgb", "label": "XGBoost"},
    {"key": "svm", "label": "SVM"},
)


class OmicsMLP(nn.Module):
    def __init__(self, n_in: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 64),
            nn.ReLU(),
            nn.Dropout(DROP),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(DROP),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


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


def valid_mask(
    labels: np.ndarray, counts: np.ndarray, min_bin_size: int = MIN_BIN
) -> np.ndarray:
    keep = np.zeros(len(labels), dtype=bool)
    for count in np.unique(counts):
        chosen = counts == count
        y = labels[chosen]
        if y.size < min_bin_size or np.unique(y).size < 2:
            continue
        keep |= chosen
    return keep


def load_omics_labeled_go(root: Path | None = None):
    data_dir = Path(root) if root is not None else DATA_DIR
    omics = pd.read_csv(data_dir / "feature" / "multiomics_features.tsv", sep="\t")
    omics = omics.rename(columns={omics.columns[0]: "gene"})
    omics["gene"] = omics["gene"].astype(str)
    labels = pd.read_csv(data_dir / "label" / "pancan_genelist_for_train.tsv", sep="\t")
    labels = labels.rename(
        columns={labels.columns[0]: "gene", labels.columns[1]: "label"}
    )
    labels["gene"] = labels["gene"].astype(str)

    names = np.load(data_dir / "processed" / "go_gene_names.npy", allow_pickle=True)
    masks = np.load(data_dir / "processed" / "go_masks.npy")
    go_count = {
        str(name): int(np.asarray(mask, dtype=bool).sum())
        for name, mask in zip(names, masks)
    }

    frame = omics.merge(labels, on="gene", how="inner")
    frame["go_count"] = frame["gene"].map(lambda gene: int(go_count.get(gene, 0)))
    n_no_go = int((frame["go_count"] < 1).sum())
    frame = frame[frame["go_count"] >= 1].reset_index(drop=True)
    feature_cols = [
        col for col in frame.columns if col not in {"gene", "label", "go_count"}
    ]
    x = frame[feature_cols].to_numpy(dtype=np.float32)
    y = frame["label"].to_numpy(dtype=np.float32)
    counts = frame["go_count"].to_numpy(dtype=np.int32)
    n_pos = int((y > 0.5).sum())
    n_neg = int((y <= 0.5).sum())
    print(
        f"omics_labeled_go={len(frame)} dropped_no_go={n_no_go} "
        f"positive={n_pos} negative={n_neg} n_features={x.shape[1]} "
        f"go_count_min={int(counts.min())}",
        flush=True,
    )
    return x, y, counts, frame["gene"].to_numpy()


def _loader(
    x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int
) -> DataLoader:
    dataset = TensorDataset(
        torch.as_tensor(x, dtype=torch.float32),
        torch.as_tensor(y, dtype=torch.float32),
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, generator=generator
    )


def fit_mlp(
    x_train, y_train, x_val, y_val, device: torch.device, seed: int
) -> np.ndarray:
    set_seed(seed)
    model = OmicsMLP(x_train.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = bce_loss(y_train, device)
    train_loader = _loader(x_train, y_train, BATCH_SIZE, True, seed)
    x_val_t = torch.as_tensor(x_val, dtype=torch.float32, device=device)
    best = {"epoch": 0, "auprc": -1.0, "auroc": -1.0, "scores": None}
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            scores = torch.sigmoid(model(x_val_t)).detach().cpu().numpy()
        auroc, auprc = auroc_auprc(y_val, scores)
        improved = auprc > best["auprc"] or (
            auprc == best["auprc"] and auroc > best["auroc"]
        )
        if improved:
            best = {"epoch": epoch, "auprc": auprc, "auroc": auroc, "scores": scores}
        if epoch - best["epoch"] >= PATIENCE:
            break
    if best["scores"] is None:
        raise RuntimeError("MLP stored no validation scores")
    return best["scores"]


def fit_rf(x_train, y_train, x_val, seed: int) -> np.ndarray:
    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=seed,
        n_jobs=1,
    )
    model.fit(x_train, y_train.astype(int))
    return model.predict_proba(x_val)[:, 1]


def fit_xgb(x_train, y_train, x_val, seed: int) -> np.ndarray:
    n_pos = float((y_train > 0.5).sum())
    n_neg = float((y_train <= 0.5).sum())
    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=n_neg / n_pos,
        random_state=seed,
        n_jobs=1,
        eval_metric="logloss",
        verbosity=0,
    )
    model.fit(x_train, y_train.astype(int))
    return model.predict_proba(x_val)[:, 1]


def fit_svm(x_train, y_train, x_val, seed: int) -> np.ndarray:
    model = SVC(kernel="rbf", class_weight="balanced", random_state=seed)
    model.fit(x_train, y_train.astype(int))
    return model.decision_function(x_val)


def fold_metrics(y_val, scores, counts) -> dict:
    keep = valid_mask(y_val, counts)
    pooled_auroc, pooled_auprc = auroc_auprc(y_val[keep], scores[keep])
    macro = macro_by_term_count(y_val, scores, counts, min_bin_size=MIN_BIN)
    return {
        "pooled_auroc": pooled_auroc,
        "pooled_auprc": pooled_auprc,
        "macro_auroc": macro["macro_auroc"],
        "macro_auprc": macro["macro_auprc"],
        "n_bins_valid": macro["n_bins_valid"],
        "n_genes": int(keep.sum()),
        "n_val": int(len(y_val)),
    }


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, group in frame.groupby("key", sort=False):
        pooled_auroc_mean, _ = mean_std(group["pooled_auroc"])
        pooled_auprc_mean, _ = mean_std(group["pooled_auprc"])
        rows.append(
            {
                "key": key,
                "label": group["label"].iloc[0],
                "n": len(group),
                "pooled_auroc_mean": pooled_auroc_mean,
                "pooled_auroc_std": mean_std(group["pooled_auroc"])[1],
                "pooled_auprc_mean": pooled_auprc_mean,
                "pooled_auprc_std": mean_std(group["pooled_auprc"])[1],
                "macro_auroc_mean": float(group["macro_auroc"].mean()),
                "macro_auroc_std": mean_std(group["macro_auroc"])[1],
                "macro_auprc_mean": float(group["macro_auprc"].mean()),
                "macro_auprc_std": mean_std(group["macro_auprc"])[1],
                "n_genes_mean": float(group["n_genes"].mean()),
                "n_bins_mean": float(group["n_bins_valid"].mean()),
            }
        )
    return pd.DataFrame(rows)


def run(device: torch.device, out_dir: Path) -> None:
    x, y, counts, genes = load_omics_labeled_go()
    out_dir.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = []
    n_folds = ROUNDS * FOLDS
    fold_i = 0
    for repeat in range(1, ROUNDS + 1):
        seed = BASE_SEED + repeat - 1
        splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        for fold, (train_pos, val_pos) in enumerate(
            splitter.split(x, y.astype(int)), start=1
        ):
            fold_i += 1
            train_seed = seed + fold
            x_train, x_val = x[train_pos], x[val_pos]
            y_train, y_val = y[train_pos], y[val_pos]
            counts_val = counts[val_pos]
            scaler = StandardScaler()
            x_train_z = scaler.fit_transform(x_train)
            x_val_z = scaler.transform(x_val)

            scores = {
                "mlp": fit_mlp(x_train_z, y_train, x_val_z, y_val, device, train_seed),
                "rf": fit_rf(x_train, y_train, x_val, train_seed),
                "xgb": fit_xgb(x_train, y_train, x_val, train_seed),
                "svm": fit_svm(x_train_z, y_train, x_val_z, train_seed),
            }
            for spec in MODELS:
                directory = (
                    out_dir
                    / spec["key"]
                    / f"round_{repeat:02d}_seed_{seed}"
                    / f"fold_{fold:02d}"
                )
                directory.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(
                    {
                        "gene": genes[val_pos],
                        "label": y_val,
                        "score": scores[spec["key"]],
                        "go_count": counts_val,
                        "repeat": repeat,
                        "fold": fold,
                    }
                ).to_csv(
                    directory / "validation_predictions.tsv",
                    sep="\t",
                    index=False,
                    float_format="%.17g",
                )
                metrics = fold_metrics(
                    y_val, np.asarray(scores[spec["key"]], dtype=float), counts_val
                )
                rows.append(
                    {
                        "key": spec["key"],
                        "label": spec["label"],
                        "repeat": repeat,
                        "fold": fold,
                        "split_seed": seed,
                        "train_seed": train_seed,
                        **metrics,
                    }
                )
            last = rows[-1]
            print(
                f"round {repeat}/{ROUNDS} fold {fold}/{FOLDS} ({fold_i}/{n_folds}) "
                f"n_val={last['n_val']} n_genes={last['n_genes']} bins={last['n_bins_valid']}",
                flush=True,
            )

    frame = pd.DataFrame(rows)
    order = {row["key"]: i for i, row in enumerate(MODELS)}
    frame["_ord"] = frame["key"].map(order)
    frame = frame.sort_values(["_ord", "repeat", "fold"]).drop(columns="_ord")
    frame.to_csv(out_dir / "fold_metrics.tsv", sep="\t", index=False)
    summary = summarize(frame)
    summary.to_csv(out_dir / "summary.tsv", sep="\t", index=False)
    frame.to_csv(CACHE / "omics_tabular_fold_metrics.tsv", sep="\t", index=False)
    summary.to_csv(CACHE / "omics_tabular_summary.tsv", sep="\t", index=False)
    payload = {
        "universe": "omics ∩ labels ∩ GO",
        "n_genes": int(len(y)),
        "n_positive": int((y > 0.5).sum()),
        "n_negative": int((y <= 0.5).sum()),
        "rounds": ROUNDS,
        "folds": FOLDS,
        "macro_min_bin_size": MIN_BIN,
        "models": summary.to_dict(orient="records"),
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2))
    print(summary.to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train omics-only tabular baselines")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=ROOT / "results" / "omics-tabular-10x5CV"
    )
    args = parser.parse_args()
    run(torch.device(args.device), args.out_dir)


if __name__ == "__main__":
    main()
