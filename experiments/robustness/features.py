"""Zero unavailable omics entries on the existing feature matrix."""

from __future__ import annotations

import numpy as np
import torch

from .config import MODALITY_COLS


def clone_multiomics(matrix) -> np.ndarray:
    if torch.is_tensor(matrix):
        return matrix.detach().cpu().numpy().copy()
    return np.asarray(matrix, dtype=np.float32).copy()


def apply_gene_mask(matrix, gene_index: np.ndarray) -> np.ndarray:
    out = clone_multiomics(matrix)
    if gene_index.size:
        out[np.asarray(gene_index, dtype=np.int64)] = 0.0
    return out


def apply_modality_mask(matrix, condition: str) -> np.ndarray:
    out = clone_multiomics(matrix)
    spec = MODALITY_COLS[condition]
    if spec is None:
        return out
    mode, cols = spec
    if mode == "zero":
        out[:, cols] = 0.0
    else:
        keep = np.zeros(out.shape[1], dtype=bool)
        keep[cols] = True
        out[:, ~keep] = 0.0
    return out


def original_has_omics(matrix) -> np.ndarray:
    arr = clone_multiomics(matrix)
    return np.any(arr != 0, axis=1)
