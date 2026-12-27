#!/usr/bin/env python3
"""Prepare 2024-11-03 GO assets and CGC v101/v104 temporal labels.

Does not touch the main-experiment OBO, sequences, or PPI graph.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ifsot.dataset import DATA_DIR, _read_ppi

RELEASE = "2024-11-03"
RAW = DATA_DIR / "raw" / f"go_{RELEASE}"
OBO_PATH = RAW / "go.obo"
GAF_PATH = RAW / "goa_human.gaf"
PPI_PATH = DATA_DIR / "graph" / "string_SYMBOLS_highconf.tsv"
V101_PATH = DATA_DIR / "label" / "Cosmic_CancerGeneCensus_v101_GRCh38.tsv"
V104_PATH = DATA_DIR / "label" / "Cosmic_CancerGeneCensus_v104_GRCh38.tsv"
OUT_TEXTS = DATA_DIR / "processed" / f"temporal_{RELEASE}" / "go_term_texts.json"
OUT_V101 = DATA_DIR / "label" / "cgc_v101_train_pos.tsv"
OUT_V104_NEW = DATA_DIR / "label" / "cgc_v104_new_test_pos.tsv"
OUT_SUMMARY = DATA_DIR / "label" / "temporal_split_summary.json"


def load_census_symbols(path: Path) -> list[str]:
    frame = pd.read_csv(path, sep="\t", usecols=["GENE_SYMBOL"])
    symbols = (
        frame["GENE_SYMBOL"]
        .dropna()
        .astype(str)
        .str.strip()
        .loc[lambda s: s != ""]
        .drop_duplicates()
        .tolist()
    )
    if not symbols:
        raise ValueError(f"no GENE_SYMBOL values in {path}")
    return symbols


def write_sliced_labels() -> dict:
    v101 = load_census_symbols(V101_PATH)
    v104 = load_census_symbols(V104_PATH)
    v101_set = set(v101)
    v104_new = [gene for gene in v104 if gene not in v101_set]
    pd.DataFrame({"GENE_SYMBOL": v101}).to_csv(OUT_V101, sep="\t", index=False)
    pd.DataFrame({"GENE_SYMBOL": v104_new}).to_csv(OUT_V104_NEW, sep="\t", index=False)
    summary = {
        "v101_n": len(v101),
        "v104_n": len(v104),
        "v104_new_n": len(v104_new),
        "v104_new_symbols": v104_new,
        "train_pos": str(OUT_V101.relative_to(ROOT)),
        "test_pos_new": str(OUT_V104_NEW.relative_to(ROOT)),
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def parse_obo_terms(
    path: Path,
) -> tuple[dict[str, dict[str, str]], dict[str, str], set[str]]:
    """Return name/def by live id, alt/obsolete → canonical, and live ids."""
    live: set[str] = set()
    canonical: dict[str, str] = {}
    records: dict[str, dict[str, str]] = {}
    in_term = False
    term_id = None
    obsolete = False
    replaced = None
    name = ""
    definition = ""
    alts: list[str] = []

    def commit() -> None:
        if term_id is None or not term_id.startswith("GO:"):
            return
        primary = replaced if obsolete and replaced is not None else term_id
        if not obsolete:
            live.add(term_id)
            records[term_id] = {"name": name, "definition": definition}
        elif replaced is not None:
            canonical[term_id] = replaced
        for alt in alts:
            canonical[alt] = primary

    with path.open() as handle:
        for raw in handle:
            line = raw.strip()
            if line == "[Term]":
                commit()
                in_term = True
                term_id = None
                obsolete = False
                replaced = None
                name = ""
                definition = ""
                alts = []
                continue
            if line.startswith("[") and line.endswith("]"):
                commit()
                in_term = False
                term_id = None
                continue
            if not in_term:
                continue
            if line.startswith("id:"):
                term_id = line.split()[1]
            elif line.startswith("name:"):
                name = line.split(":", 1)[1].strip()
            elif line.startswith("def:"):
                payload = line.split(":", 1)[1].strip()
                if payload.startswith('"'):
                    end = payload.find('"', 1)
                    definition = payload[1:end] if end > 0 else payload.strip('"')
                else:
                    definition = payload
            elif line.startswith("alt_id:"):
                alts.append(line.split()[1])
            elif line.startswith("is_obsolete:"):
                obsolete = line.split(":", 1)[1].strip().lower() == "true"
            elif line.startswith("replaced_by:"):
                replaced = line.split()[1]
        commit()
    return records, canonical, live


def resolve_term(term: str, live: set[str], canonical: dict[str, str]) -> str | None:
    seen: set[str] = set()
    current = term
    while current in canonical and current not in seen:
        seen.add(current)
        current = canonical[current]
    if current in live:
        return current
    return None


def used_go_terms(
    ppi_genes: set[str], gaf_path: Path, live: set[str], canonical: dict[str, str]
) -> set[str]:
    used: set[str] = set()
    with gaf_path.open() as handle:
        for line in handle:
            if not line or line.startswith("!"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 5:
                continue
            symbol = cols[2].strip()
            qualifier = cols[3]
            go_id = cols[4].strip()
            if symbol not in ppi_genes:
                continue
            if "NOT" in qualifier.split("|"):
                continue
            if not go_id.startswith("GO:"):
                continue
            resolved = resolve_term(go_id, live, canonical)
            if resolved is not None:
                used.add(resolved)
            elif go_id in live:
                used.add(go_id)
    return used


def write_term_texts() -> dict:
    if not OBO_PATH.is_file():
        raise FileNotFoundError(OBO_PATH)
    if not GAF_PATH.is_file():
        raise FileNotFoundError(GAF_PATH)
    ppi_genes, _ = _read_ppi(PPI_PATH)
    ppi_set = set(ppi_genes)
    records, canonical, live = parse_obo_terms(OBO_PATH)
    used = used_go_terms(ppi_set, GAF_PATH, live, canonical)
    texts = {}
    missing_text = 0
    for term in sorted(used):
        rec = records.get(term)
        if rec is None:
            missing_text += 1
            texts[term] = {"name": "", "definition": ""}
        else:
            texts[term] = rec
    OUT_TEXTS.parent.mkdir(parents=True, exist_ok=True)
    OUT_TEXTS.write_text(json.dumps(texts, indent=2, ensure_ascii=False) + "\n")
    return {
        "ppi_genes": len(ppi_set),
        "used_go_terms": len(texts),
        "missing_name_def": missing_text,
        "term_texts": str(OUT_TEXTS.relative_to(ROOT)),
    }


def main() -> None:
    labels = write_sliced_labels()
    terms = write_term_texts()
    print(
        f"v101={labels['v101_n']} v104={labels['v104_n']} "
        f"v104_new={labels['v104_new_n']} "
        f"used_go={terms['used_go_terms']} ppi_genes={terms['ppi_genes']}",
        flush=True,
    )
    print(f"wrote {OUT_V101}", flush=True)
    print(f"wrote {OUT_V104_NEW}", flush=True)
    print(f"wrote {OUT_SUMMARY}", flush=True)
    print(f"wrote {OUT_TEXTS}", flush=True)


if __name__ == "__main__":
    main()
