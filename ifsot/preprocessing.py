"""Build GO sequences from direct annotations in a GAF and an OBO.

The main study keeps all human symbols for the multi-omics-only analysis.
Graph model loaders then intersect them with STRING. Historical preprocessing
applies the STRING restriction up front. Negated annotations are excluded.
Alternative and obsolete IDs are resolved before deduplication and sorting.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .dataset import (
    PAD_ID,
    UNK_ID,
    _obo_data_version,
    _parse_go_obo,
    _read_ppi,
    _resolve_term,
)

MAIN_PROCESSED_NAMES = (
    "go_sequences.npy",
    "go_masks.npy",
    "go_gene_names.npy",
    "go_vocab.json",
)


def gaf_terms_by_gene(
    gaf_path: Path,
    ppi_genes: set[str] | None,
    live: set[str],
    canonical: dict[str, str],
) -> dict[str, set[str]]:
    by_gene: dict[str, set[str]] = {}
    import gzip

    opener = gzip.open if gaf_path.suffix == ".gz" else open
    with opener(gaf_path, "rt") as handle:
        for line in handle:
            if not line or line.startswith("!"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 5:
                continue
            symbol = cols[2].strip()
            if not symbol or (ppi_genes is not None and symbol not in ppi_genes):
                continue
            if "NOT" in cols[3].split("|"):
                continue
            go_id = cols[4].strip()
            if not go_id.startswith("GO:"):
                continue
            resolved = _resolve_term(go_id, live, canonical)
            if resolved is None:
                continue
            by_gene.setdefault(symbol, set()).add(resolved)
    return by_gene


def build_go_sequences(
    *,
    obo_path: Path,
    gaf_path: Path,
    ppi_path: Path,
    out_dir: Path,
    expected_obo: str | None = None,
    all_symbols: bool = False,
) -> dict:
    if not obo_path.is_file():
        raise FileNotFoundError(obo_path)
    if not gaf_path.is_file():
        raise FileNotFoundError(gaf_path)
    if not ppi_path.is_file():
        raise FileNotFoundError(ppi_path)
    obo_ver = _obo_data_version(obo_path)
    if expected_obo is not None and obo_ver != expected_obo:
        raise ValueError(f"{obo_path} is {obo_ver}, expected {expected_obo}")

    ppi_genes, _ = _read_ppi(ppi_path)
    live, canonical, _ = _parse_go_obo(obo_path)
    by_gene = gaf_terms_by_gene(
        gaf_path, None if all_symbols else set(ppi_genes), live, canonical
    )
    kept = (
        sorted(by_gene)
        if all_symbols
        else [gene for gene in ppi_genes if gene in by_gene]
    )
    if not kept:
        raise ValueError(f"no STRING gene has a GAF annotation in {gaf_path}")

    used = sorted({term for gene in kept for term in by_gene[gene]})
    vocab = {"<PAD>": PAD_ID, "<UNK>": UNK_ID}
    vocab.update({term: i + 2 for i, term in enumerate(used)})
    lengths = [len(by_gene[gene]) for gene in kept]
    max_len = int(max(lengths))
    sequences = np.zeros((len(kept), max_len), dtype=np.int64)
    masks = np.zeros((len(kept), max_len), dtype=bool)
    for i, gene in enumerate(kept):
        tokens = [vocab[term] for term in sorted(by_gene[gene])]
        n = len(tokens)
        sequences[i, :n] = tokens
        masks[i, :n] = True

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "go_sequences.npy", sequences)
    np.save(out_dir / "go_masks.npy", masks)
    np.save(out_dir / "go_gene_names.npy", np.asarray(kept, dtype=object))
    (out_dir / "go_vocab.json").write_text(json.dumps(vocab, indent=2) + "\n")
    stats = {
        "obo": obo_ver,
        "obo_path": obo_path.name,
        "gaf_path": gaf_path.name,
        "ppi_path": ppi_path.name,
        "ppi_genes": len(ppi_genes),
        "genes_with_gaf": len(kept),
        "n_terms": len(used),
        "vocab_size": len(vocab),
        "max_terms": max_len,
        "median_terms": float(np.median(lengths)),
    }
    return stats
