"""Shared constants for Figure 4 missingness / limited-label experiments."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed" / "robustness"
RESULTS = ROOT / "results" / "robustness"
GONULL_RESULTS = ROOT / "results" / "robustness_go_null"
CKPT = {
    "ifsot": ROOT / "results" / "ifsot-10x5CV",
    "emogi": ROOT / "results" / "emogi-10x5CV",
    "hgdc": ROOT / "results" / "hgdc-10x5CV",
    "modig": ROOT / "results" / "modig-full-10x5CV",
}

ROUNDS = 10
FOLDS = 5
BASE_SEED = 42
MASK_SEED = 2026
BATCH_SIZE = 128

MASK_RATES = (0, 25, 50, 75, 100)
LABEL_BUDGETS = (10, 20, 50, 100, 200, 500, "all")
METHODS = ("ifsot", "emogi", "hgdc", "modig")
PANELS = ("4a", "4b", "4c", "4d", "4e")

# Column blocks in data/feature/multiomics_features.tsv
MODALITY_COLS = {
    "all": None,
    "without_snv": ("zero", slice(0, 16)),
    "without_cna": ("zero", slice(48, 64)),
    "without_expression": ("zero", slice(32, 48)),
    "without_methylation": ("zero", slice(16, 32)),
    "expression_only": ("keep", slice(32, 48)),
}
MODALITY_ORDER = (
    "all",
    "without_snv",
    "without_cna",
    "without_expression",
    "without_methylation",
    "expression_only",
)
MODALITY_LABELS = {
    "all": "All",
    "without_snv": "w/o SNV",
    "without_cna": "w/o CNA",
    "without_expression": "w/o expr.",
    "without_methylation": "w/o meth.",
    "expression_only": "Expr. only",
}

HEATMAP_ROW_ORDER = ("ifsot", "modig", "hgdc", "emogi")
METHOD_LABELS = {
    "ifsot": "IFSoT",
    "modig": "MODIG",
    "hgdc": "HGDC",
    "emogi": "EMOGI",
}

REUSE_MAIN = {
    ("4a", "mask0"),
    ("4d", "all"),
    ("4c", "labels_all"),
    ("4e", "reference"),
}
ALIAS = {
    ("4e", "omics_limited"): ("4a", "mask75"),
    ("4e", "labels_limited"): ("4c", "labels20"),
}


def mask_condition(rate: int) -> str:
    return f"mask{int(rate)}"


def label_condition(budget) -> str:
    return "labels_all" if budget == "all" else f"labels{int(budget)}"


def fold_dir(root: Path, repeat: int, seed: int, fold: int) -> Path:
    return root / f"round_{repeat:02d}_seed_{seed}" / f"fold_{fold:02d}"


def job_dir(
    panel: str, method: str, condition: str, results: Path | None = None
) -> Path:
    root = RESULTS if results is None else results
    return root / panel / method / condition


def gonull_job_dir(mode: str, condition: str) -> Path:
    return GONULL_RESULTS / mode / condition
