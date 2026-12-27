"""Readers for the article's supplementary workbooks and local training outputs."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def sheet(number, title, nrows=None, header=3):
    stem = "Tables" if number == "tables" else f"Data_{number}"
    path = ROOT / "data/supplementary" / f"Supplementary_{stem}.xlsx"
    if not path.is_file():
        raise FileNotFoundError(
            f"Place the article's {path.name} in data/supplementary/ or use local mode after training."
        )
    return pd.read_excel(
        path, sheet_name=title, header=header, nrows=nrows, engine="openpyxl"
    ).dropna(how="all")


def read(path):
    return pd.read_csv(path, sep="\t", float_precision="round_trip")


def folds(folder):
    paths = sorted((RESULTS / folder).glob("round_*/fold_*/validation_predictions.tsv"))
    if not paths:
        raise FileNotFoundError(
            f"No validation predictions in {folder}. Run the corresponding training stage."
        )
    for path in paths:
        v = read(path)
        if (
            v.gene.duplicated().any()
            or len(v[["repeat", "fold"]].drop_duplicates()) != 1
        ):
            raise ValueError(f"Invalid fold in {path}")
        yield v


def scores(folder):
    return (
        read(RESULTS / folder / "fold_metrics.tsv")
        .set_index(["repeat", "fold"], verify_integrity=True)
        .sort_index()
    )


def contrast(left, right):
    if not left.index.equals(right.index):
        raise ValueError("Paired results must refer to identical splits.")
    repeat = (left - right).groupby(level="repeat").mean()
    return pd.DataFrame(
        {
            "mean difference": repeat.mean(),
            "SD": repeat.std(),
            "positive repeats": (repeat > 0).sum(),
            "repeats": len(repeat),
        }
    )
