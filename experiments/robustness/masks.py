"""Nested extra-gene feature masks shared by all Figure 4 methods."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from .config import DATA_DIR, MASK_RATES, MASK_SEED, ROUNDS
from ifsot.dataset import load_dataset


def maskable_indices(multiomics: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.any(multiomics != 0, axis=1)).astype(np.int64)


def generate_gene_masks(multiomics: np.ndarray, n_repeats: int = ROUNDS) -> dict:
    idx = maskable_indices(multiomics)
    n = int(idx.size)
    orders = np.zeros((n_repeats, n), dtype=np.int64)
    prefixes = {}
    for repeat in range(1, n_repeats + 1):
        rng = np.random.default_rng(MASK_SEED + repeat - 1)
        order = rng.permutation(idx)
        orders[repeat - 1] = order
        for rate in MASK_RATES:
            k = int(round(rate / 100.0 * n))
            prefixes[(repeat, rate)] = order[:k].copy()
    return {"maskable": idx, "orders": orders, "prefixes": prefixes, "n_maskable": n}


def save_gene_masks(payload: dict, path: Path | None = None) -> Path:
    path = path or (DATA_DIR / "gene_masks.npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    packed = {
        "maskable": payload["maskable"],
        "orders": payload["orders"],
        "n_maskable": np.int64(payload["n_maskable"]),
    }
    for (repeat, rate), genes in payload["prefixes"].items():
        packed[f"r{repeat:02d}_p{int(rate):03d}"] = genes
    np.savez_compressed(path, **packed)
    return path


def load_gene_masks(path: Path | None = None) -> dict:
    path = path or (DATA_DIR / "gene_masks.npz")
    blob = np.load(path)
    prefixes = {}
    for repeat in range(1, ROUNDS + 1):
        for rate in MASK_RATES:
            prefixes[(repeat, rate)] = blob[f"r{repeat:02d}_p{int(rate):03d}"]
    return {
        "maskable": blob["maskable"],
        "orders": blob["orders"],
        "prefixes": prefixes,
        "n_maskable": int(blob["n_maskable"]),
    }


def masked_genes(masks: dict, repeat: int, rate: int) -> np.ndarray:
    return np.asarray(masks["prefixes"][(repeat, int(rate))], dtype=np.int64)


def main() -> None:
    data = load_dataset()
    payload = generate_gene_masks(data.graphs.multiomics.numpy())
    path = save_gene_masks(payload)
    n = payload["n_maskable"]
    print(
        f"wrote {path} maskable={n} "
        + " ".join(f"{rate}%={int(round(rate / 100.0 * n))}" for rate in MASK_RATES),
        flush=True,
    )


if __name__ == "__main__":
    main()
