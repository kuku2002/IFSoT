"""2024-11-03 GO slice: GAF sequences, OBO term graph, temporal embeddings.

Does not touch main-experiment go_sequences.npy / go_vocab.json / 2025-10-10 OBO.
"""

from __future__ import annotations

import json

import numpy as np
import torch

from .dataset import (
    DATA_DIR,
    IFSoTData,
    OmicsGraphs,
    _edge_index,
    _load_labels,
    _load_multiomics,
    _load_term_embeddings,
    _obo_data_version,
    _read_ppi,
    _term_graph,
)
from .preprocessing import build_go_sequences

TEMPORAL_RELEASE = "2024-11-03"
EXPECTED_TEMPORAL_OBO = f"releases/{TEMPORAL_RELEASE}"
TEMPORAL_RAW = DATA_DIR / "raw" / f"go_{TEMPORAL_RELEASE}"
TEMPORAL_PROCESSED = DATA_DIR / "processed" / f"temporal_{TEMPORAL_RELEASE}"
TEMPORAL_OBO = TEMPORAL_RAW / "go.obo"
TEMPORAL_GAF = TEMPORAL_RAW / "goa_human.gaf"
TEMPORAL_EMBEDDINGS = (
    DATA_DIR / "embeddings" / f"go_term_embeddings_GO-{TEMPORAL_RELEASE}_3072d.pickle"
)
SEQ_PATH = TEMPORAL_PROCESSED / "go_sequences.npy"
MASK_PATH = TEMPORAL_PROCESSED / "go_masks.npy"
NAME_PATH = TEMPORAL_PROCESSED / "go_gene_names.npy"
VOCAB_PATH = TEMPORAL_PROCESSED / "go_vocab.json"


def build_temporal_sequences() -> dict:
    stats = build_go_sequences(
        obo_path=TEMPORAL_OBO,
        gaf_path=TEMPORAL_GAF,
        ppi_path=DATA_DIR / "graph/string_SYMBOLS_highconf.tsv",
        out_dir=TEMPORAL_PROCESSED,
        expected_obo=EXPECTED_TEMPORAL_OBO,
    )
    print(
        f"temporal GO {stats['obo']} genes={stats['genes_with_gaf']}/{stats['ppi_genes']} "
        f"terms={stats['n_terms']} max_len={stats['max_terms']} "
        f"median={stats['median_terms']:.1f}",
        flush=True,
    )
    return stats


def _cache_ready() -> bool:
    return (
        SEQ_PATH.is_file()
        and MASK_PATH.is_file()
        and NAME_PATH.is_file()
        and VOCAB_PATH.is_file()
    )


def load_temporal_dataset() -> IFSoTData:
    if not _cache_ready():
        print("building temporal GO sequences from 2024-11-03 GAF …", flush=True)
        build_temporal_sequences()
    if not TEMPORAL_EMBEDDINGS.is_file():
        raise FileNotFoundError(TEMPORAL_EMBEDDINGS)
    obo_ver = _obo_data_version(TEMPORAL_OBO)
    if obo_ver != EXPECTED_TEMPORAL_OBO:
        raise ValueError(
            f"{TEMPORAL_OBO} is {obo_ver}, expected {EXPECTED_TEMPORAL_OBO}"
        )
    ppi_genes, ppi_pairs = _read_ppi(DATA_DIR / "graph/string_SYMBOLS_highconf.tsv")
    sequences_np = np.load(SEQ_PATH)
    masks_np = np.load(MASK_PATH)
    names = np.load(NAME_PATH, allow_pickle=True)
    if sequences_np.shape != masks_np.shape:
        raise ValueError(
            f"sequence/mask shape mismatch: {sequences_np.shape} vs {masks_np.shape}"
        )
    name_to_row = {str(name): i for i, name in enumerate(names)}
    kept = []
    seq_rows = []
    mask_rows = []
    for gene in ppi_genes:
        row = name_to_row.get(gene)
        if row is None:
            continue
        mask = np.asarray(masks_np[row], dtype=bool)
        if not mask.any():
            continue
        kept.append(gene)
        seq_rows.append(sequences_np[row])
        mask_rows.append(mask)
    if not kept:
        raise ValueError("no PPI gene remains after 2024-11-03 GAF filter")
    sequences = torch.as_tensor(np.stack(seq_rows), dtype=torch.long)
    masks = torch.as_tensor(np.stack(mask_rows), dtype=torch.bool)
    with VOCAB_PATH.open() as handle:
        vocab = {str(term): int(idx) for term, idx in json.load(handle).items()}
    ppi_edge_index = _edge_index(kept, ppi_pairs)
    go_index, term_edge_index, n_terms, n_annotated, n_dropped = _term_graph(
        sequences,
        masks,
        vocab,
        TEMPORAL_OBO,
    )
    embeddings = _load_term_embeddings(TEMPORAL_EMBEDDINGS, vocab)
    n_embed = (
        int((embeddings.numpy() != 0).any(axis=1).sum()) if embeddings.numel() else 0
    )
    multiomics = _load_multiomics(DATA_DIR / "feature/multiomics_features.tsv", kept)
    labels, label_mask = _load_labels(
        DATA_DIR / "label/pancan_genelist_for_train.tsv", kept
    )
    print(
        f"temporal genes={len(kept)} labeled={int(label_mask.sum())} "
        f"go_annotated={n_annotated} go_dropped={n_dropped} "
        f"go_nodes={n_terms} vocab={len(vocab)} embedded={n_embed} "
        f"obo={obo_ver} embeddings={TEMPORAL_EMBEDDINGS.name}",
        flush=True,
    )
    return IFSoTData(
        genes=kept,
        sequences=sequences,
        masks=masks,
        labels=labels,
        label_mask=label_mask,
        embeddings=embeddings,
        graphs=OmicsGraphs(
            multiomics=multiomics,
            ppi_edge_index=ppi_edge_index,
            go_index=go_index,
            term_edge_index=term_edge_index,
            n_terms=n_terms,
        ),
    )
