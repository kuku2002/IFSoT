"""Nested stratified training-label subsets shared by all Figure 4 methods."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from .config import (
    BASE_SEED,
    DATA_DIR,
    FOLDS,
    LABEL_BUDGETS,
    MASK_SEED,
    ROUNDS,
)
from ifsot.dataset import load_dataset


def _nested_subset(
    train_ids: list[int], y_train: np.ndarray, seed: int
) -> dict[str, list[int]]:
    pos = np.asarray(train_ids, dtype=np.int64)[y_train > 0.5]
    neg = np.asarray(train_ids, dtype=np.int64)[y_train <= 0.5]
    rng = np.random.default_rng(seed)
    rng.shuffle(pos)
    rng.shuffle(neg)
    n_train = len(train_ids)
    n_pos = int(pos.size)
    rate = n_pos / n_train if n_train else 0.5
    out = {"all": [int(i) for i in train_ids]}
    for budget in LABEL_BUDGETS:
        if budget == "all":
            continue
        n = min(int(budget), n_train)
        n_p = int(round(n * rate))
        n_p = min(max(n_p, 1 if n_pos else 0), n_pos, n - (1 if neg.size else 0))
        n_n = n - n_p
        if n_n > int(neg.size):
            n_n = int(neg.size)
            n_p = n - n_n
        chosen = np.concatenate([pos[:n_p], neg[:n_n]])
        out[str(int(budget))] = [int(i) for i in chosen.tolist()]
    return out


def generate_label_subsets(labeled: list[int], y_labeled: np.ndarray) -> dict:
    payload = {
        "budgets": [b if b == "all" else int(b) for b in LABEL_BUDGETS],
        "folds": {},
    }
    for repeat in range(1, ROUNDS + 1):
        seed = BASE_SEED + repeat - 1
        splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        for fold, (train_pos, val_pos) in enumerate(
            splitter.split(labeled, y_labeled), start=1
        ):
            train_ids = [labeled[i] for i in train_pos]
            val_ids = [labeled[i] for i in val_pos]
            y_train = y_labeled[train_pos]
            subsets = _nested_subset(
                train_ids, y_train, MASK_SEED + 1000 * repeat + fold
            )
            payload["folds"][f"r{repeat:02d}_f{fold:02d}"] = {
                "repeat": repeat,
                "fold": fold,
                "split_seed": seed,
                "train_ids": [int(i) for i in train_ids],
                "val_ids": [int(i) for i in val_ids],
                "subsets": subsets,
            }
    return payload


def save_label_subsets(payload: dict, path: Path | None = None) -> Path:
    path = path or (DATA_DIR / "label_subsets.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return path


def load_label_subsets(path: Path | None = None) -> dict:
    path = path or (DATA_DIR / "label_subsets.json")
    return json.loads(path.read_text())


def fold_split(payload: dict, repeat: int, fold: int) -> dict:
    return payload["folds"][f"r{repeat:02d}_f{fold:02d}"]


def train_ids_for(payload: dict, repeat: int, fold: int, budget) -> list[int]:
    rec = fold_split(payload, repeat, fold)
    key = "all" if budget in {"all", "labels_all", None} else str(int(budget))
    return rec["subsets"][key]


def main() -> None:
    data = load_dataset()
    labeled = data.labeled_indices()
    y = data.labels[labeled].numpy()
    payload = generate_label_subsets(labeled, y)
    path = save_label_subsets(payload)
    rec = fold_split(payload, 1, 1)
    sizes = {k: len(v) for k, v in rec["subsets"].items()}
    print(f"wrote {path} example_fold_sizes={sizes}", flush=True)


if __name__ == "__main__":
    main()
