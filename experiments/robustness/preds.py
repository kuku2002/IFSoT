"""preds.npz layout shared by every Figure 4 condition."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import fold_dir, job_dir
from ifsot.metrics import auroc_auprc


def preds_path(
    panel: str,
    method: str,
    condition: str,
    repeat: int,
    seed: int,
    fold: int,
    *,
    results: Path | None = None,
    job: Path | None = None,
) -> Path:
    root = (
        job if job is not None else job_dir(panel, method, condition, results=results)
    )
    return fold_dir(root, repeat, seed, fold) / "preds.npz"


def save_preds(
    path: Path,
    *,
    gene_idx: np.ndarray,
    y: np.ndarray,
    score: np.ndarray,
    has_omics: np.ndarray,
    masked: np.ndarray,
    alpha: np.ndarray | None = None,
) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    gene_idx = np.asarray(gene_idx, dtype=np.int64)
    y = np.asarray(y, dtype=np.float32)
    score = np.asarray(score, dtype=np.float32)
    has = np.asarray(has_omics, dtype=bool)
    mask = np.asarray(masked, dtype=bool)
    if has.shape[0] != gene_idx.shape[0]:
        has = has[gene_idx]
    if mask.shape[0] != gene_idx.shape[0]:
        mask = mask[gene_idx]
    payload = {
        "gene_idx": gene_idx,
        "y": y,
        "score": score,
        "has_omics": has.astype(np.uint8),
        "masked": mask.astype(np.uint8),
    }
    if alpha is not None:
        payload["alpha"] = np.asarray(alpha, dtype=np.float32).reshape(-1)
    np.savez_compressed(path, **payload)
    auroc, auprc = auroc_auprc(y, score)
    return {"auroc": auroc, "auprc": auprc, "n_val": int(y.size)}


def load_preds(path: Path) -> dict:
    blob = np.load(path)
    out = {key: blob[key] for key in blob.files}
    return out


def fold_complete(predictions: Path, metrics: Path, repeat: int, fold: int) -> bool:
    """A run interrupted after saving predictions still needs its metrics."""
    if not predictions.is_file() or not metrics.is_file():
        return False
    frame = pd.read_csv(metrics, sep="\t")
    row = frame.loc[(frame["repeat"] == repeat) & (frame["fold"] == fold)]
    return len(row) == 1 and np.isfinite(row[["auroc", "auprc"]].to_numpy()).all()


def write_fold_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([row])
    if path.is_file():
        prev = pd.read_csv(path, sep="\t")
        prev = prev[
            ~((prev["repeat"] == row["repeat"]) & (prev["fold"] == row["fold"]))
        ]
        frame = pd.concat([prev, frame], ignore_index=True)
    frame = frame.sort_values(["repeat", "fold"])
    temp = path.with_suffix(".tsv.tmp")
    frame.to_csv(temp, sep="\t", index=False)
    temp.replace(path)
