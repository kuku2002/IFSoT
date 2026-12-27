"""Load GO sequences, multi-omics features, and labels.

A gene stays in the set when it is a STRING endpoint and has at least one GO
term. The Transformer sees the padded GO-id order already stored in the npy
files. The omics encoder uses STRING PPI plus an undirected GO graph: nodes are
terms directly annotated to genes in the prediction universe; edges are
is_a / relationship links from go.obo whose both ends are in that node
set. No ancestral closure, no terms outside the gene annotations.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PAD_ID = 0
UNK_ID = 1
GO_NULL_MODES = ("within_count", "random_marginal")
GO_NULL_SEED = 2026
EMBED_NULL_MODES = ("shuffled", "random")
EMBED_NULL_SEED = 2026
EXPECTED_OBO_VERSION = "releases/2025-10-10"


@dataclass
class OmicsGraphs:
    """Tensors the omics GNN reads. Kept outside the module so checkpoints stay small."""

    multiomics: torch.Tensor
    ppi_edge_index: torch.Tensor
    go_index: torch.Tensor
    term_edge_index: torch.Tensor
    n_terms: int

    def to(self, device: torch.device) -> "OmicsGraphs":
        return OmicsGraphs(
            self.multiomics.to(device),
            self.ppi_edge_index.to(device),
            self.go_index.to(device),
            self.term_edge_index.to(device),
            self.n_terms,
        )


@dataclass
class IFSoTData:
    genes: list[str]
    sequences: torch.Tensor
    masks: torch.Tensor
    labels: torch.Tensor
    label_mask: torch.Tensor
    embeddings: torch.Tensor
    graphs: OmicsGraphs

    def labeled_indices(self) -> list[int]:
        return self.label_mask.nonzero(as_tuple=True)[0].tolist()

    def loader(
        self,
        indices: Optional[Sequence[int]] = None,
        *,
        batch_size: int,
        shuffle: bool,
    ) -> DataLoader:
        dataset = _Genes(self.sequences, self.masks, self.labels, indices)
        return DataLoader(
            dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=_collate
        )


class _Genes(Dataset):
    def __init__(self, sequences, masks, labels, indices: Optional[Sequence[int]]):
        self.sequences = sequences
        self.masks = masks
        self.labels = labels
        self.indices = list(range(len(labels))) if indices is None else list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict:
        idx = self.indices[item]
        return {
            "sequence": self.sequences[idx],
            "mask": self.masks[idx],
            "gene_idx": idx,
            "label": self.labels[idx],
        }


def _collate(batch: list[dict]) -> dict:
    length = max((int(row["mask"].sum()) for row in batch), default=1)
    length = max(length, 1)
    return {
        "sequences": torch.stack([row["sequence"][:length] for row in batch]),
        "masks": torch.stack([row["mask"][:length] for row in batch]),
        "gene_indices": torch.tensor(
            [row["gene_idx"] for row in batch], dtype=torch.long
        ),
        "labels": torch.stack([row["label"] for row in batch]),
    }


def load_dataset(root: Optional[Path] = None) -> IFSoTData:
    data_dir = Path(root) if root is not None else DATA_DIR
    ppi_genes, ppi_pairs = _read_ppi(data_dir / "graph/string_SYMBOLS_highconf.tsv")
    sequences_np = np.load(data_dir / "processed/go_sequences.npy")
    masks_np = np.load(data_dir / "processed/go_masks.npy")
    names = np.load(data_dir / "processed/go_gene_names.npy", allow_pickle=True)
    if sequences_np.shape != masks_np.shape:
        raise ValueError(
            f"sequence/mask shape mismatch: {sequences_np.shape} vs {masks_np.shape}"
        )

    with (data_dir / "processed/go_vocab.json").open() as handle:
        vocab = {str(term): int(idx) for term, idx in json.load(handle).items()}
    if "<PAD>" not in vocab:
        raise ValueError("vocabulary has no <PAD> token")

    genes, sequences, masks = _keep_genes_with_go(
        ppi_genes, sequences_np, masks_np, names
    )
    ppi_edge_index = _edge_index(genes, ppi_pairs)
    go_obo = _ensure_go_obo(data_dir)
    go_index, term_edge_index, n_terms, n_annotated, n_dropped = _term_graph(
        sequences,
        masks,
        vocab,
        go_obo,
    )
    embeddings = _load_term_embeddings(
        data_dir / "embeddings/go_term_embeddings_GO-2025-10-10_3072d.pickle", vocab
    )
    multiomics = _load_multiomics(data_dir / "feature/multiomics_features.tsv", genes)
    labels, label_mask = _load_labels(
        data_dir / "label/pancan_genelist_for_train.tsv", genes
    )
    n_labeled = int(label_mask.sum())
    n_positive = int(((labels > 0.5) & (label_mask > 0.5)).sum())
    print(
        f"genes={len(genes)} labeled={n_labeled} positive={n_positive} "
        f"go_annotated={n_annotated} go_dropped={n_dropped} "
        f"go_nodes={n_terms} go_undirected_edges={term_edge_index.size(1) // 2} "
        f"ppi_undirected_edges={ppi_edge_index.size(1) // 2}"
    )
    return IFSoTData(
        genes=genes,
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


def apply_go_null(
    data: IFSoTData,
    mode: str,
    seed: int = GO_NULL_SEED,
    root: Optional[Path] = None,
) -> IFSoTData:
    """Rewrite GO term identities while keeping each gene's annotation count.

    ``within_count`` permutes whole annotation bags among genes with the same
    count. ``random_marginal`` redraws *n* terms from the universe frequency
    table. Gene–term edges used by the omics encoder are rebuilt afterwards.
    """
    if mode not in GO_NULL_MODES:
        raise ValueError(f"unknown GO null {mode}; expected one of {GO_NULL_MODES}")
    rng = np.random.default_rng(seed)
    old_counts = data.masks.sum(dim=1)
    if mode == "within_count":
        sequences, masks = _within_count_permute(data.sequences, data.masks, rng)
    else:
        sequences, masks = _random_marginal(data.sequences, data.masks, rng)
    if not torch.equal(old_counts, masks.sum(dim=1)):
        raise RuntimeError(f"GO null {mode} changed term counts")
    data_dir = Path(root) if root is not None else DATA_DIR
    with (data_dir / "processed" / "go_vocab.json").open() as handle:
        vocab = {str(term): int(idx) for term, idx in json.load(handle).items()}
    go_obo = _ensure_go_obo(data_dir)
    go_index, term_edge_index, n_terms, n_annotated, n_dropped = _term_graph(
        sequences,
        masks,
        vocab,
        go_obo,
    )
    print(
        f"go_null={mode} seed={seed} go_annotated={n_annotated} go_dropped={n_dropped} "
        f"go_nodes={n_terms} go_undirected_edges={term_edge_index.size(1) // 2}",
        flush=True,
    )
    graphs = OmicsGraphs(
        multiomics=data.graphs.multiomics,
        ppi_edge_index=data.graphs.ppi_edge_index,
        go_index=go_index,
        term_edge_index=term_edge_index,
        n_terms=n_terms,
    )
    return replace(data, sequences=sequences, masks=masks, graphs=graphs)


def apply_embed_null(
    data: IFSoTData,
    mode: str,
    seed: int = EMBED_NULL_SEED,
) -> IFSoTData:
    """Rewrite the frozen GO text table. Sequences, masks, and ME graphs stay put.

    ``shuffled`` permutes pretrained vectors among real GO IDs. ``random`` fills
    those rows with a single draw of dimension-matched Gaussians. ``<PAD>`` and
    ``<UNK>`` stay zero.
    """
    if mode not in EMBED_NULL_MODES:
        raise ValueError(
            f"unknown embed null {mode}; expected one of {EMBED_NULL_MODES}"
        )
    table = data.embeddings.clone()
    n_rows, width = table.shape
    idx = torch.tensor(
        [i for i in range(n_rows) if i not in {PAD_ID, UNK_ID}],
        dtype=torch.long,
    )
    if idx.numel() == 0:
        raise RuntimeError("embedding table has no real GO rows")
    rng = np.random.default_rng(seed)
    source = table[idx]
    if mode == "shuffled":
        perm = rng.permutation(idx.numel())
        table[idx] = source[torch.from_numpy(perm.copy())]
    else:
        filled = source.numpy()
        used = filled[np.any(filled != 0, axis=1)]
        if used.size == 0:
            raise RuntimeError("no pretrained GO vectors to match scale against")
        mean = used.mean(axis=0)
        std = np.maximum(used.std(axis=0), 1e-8)
        drawn = rng.normal(mean, std, size=(idx.numel(), width)).astype(np.float32)
        table[idx] = torch.from_numpy(drawn)
    if not torch.equal(table[PAD_ID], torch.zeros_like(table[PAD_ID])):
        raise RuntimeError("embed null moved the PAD vector")
    if UNK_ID < n_rows and not torch.equal(
        table[UNK_ID], torch.zeros_like(table[UNK_ID])
    ):
        raise RuntimeError("embed null moved the UNK vector")
    print(
        f"embed_null={mode} seed={seed} rows={int(idx.numel())} dim={width} "
        f"pad_zero={bool(table[PAD_ID].eq(0).all())}",
        flush=True,
    )
    return replace(data, embeddings=table)


def _within_count_permute(
    sequences: torch.Tensor,
    masks: torch.Tensor,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    sequences = sequences.clone()
    masks = masks.clone()
    counts = masks.sum(dim=1).cpu().numpy()
    for count in np.unique(counts):
        idx = np.flatnonzero(counts == count)
        if idx.size < 2:
            continue
        perm = rng.permutation(idx.size)
        take = torch.as_tensor(idx, dtype=torch.long)
        order = torch.as_tensor(perm, dtype=torch.long)
        sequences[take] = sequences[take][order].clone()
        masks[take] = masks[take][order].clone()
    return sequences, masks


def _random_marginal(
    sequences: torch.Tensor,
    masks: torch.Tensor,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = sequences[masks].cpu().numpy()
    tokens = tokens[(tokens != PAD_ID) & (tokens != UNK_ID)]
    if tokens.size == 0:
        raise ValueError("no GO tokens to sample from")
    uniq, freq = np.unique(tokens, return_counts=True)
    probs = freq.astype(np.float64)
    probs /= probs.sum()
    counts = masks.sum(dim=1).cpu().numpy().astype(int)
    if int(counts.max()) > uniq.size:
        raise ValueError(
            f"term count {int(counts.max())} exceeds sampled vocabulary {uniq.size}"
        )
    out_seq = torch.zeros_like(sequences)
    out_mask = torch.zeros_like(masks)
    for i, n in enumerate(counts):
        chosen = rng.choice(uniq, size=int(n), replace=False, p=probs)
        out_seq[i, :n] = torch.as_tensor(chosen, dtype=sequences.dtype)
        out_mask[i, :n] = True
    return out_seq, out_mask


def load_universe(root: Optional[Path] = None) -> IFSoTData:
    """PPI ∩ GO genes, omics, and labels. No term embeddings or GO DAG.

    Only ``-m baselines.modig`` uses this, so a MODIG job can ship without the
    3072-d embedding table. ``load_dataset`` is unchanged.
    """
    data_dir = Path(root) if root is not None else DATA_DIR
    ppi_genes, ppi_pairs = _read_ppi(data_dir / "graph/string_SYMBOLS_highconf.tsv")
    sequences_np = np.load(data_dir / "processed/go_sequences.npy")
    masks_np = np.load(data_dir / "processed/go_masks.npy")
    names = np.load(data_dir / "processed/go_gene_names.npy", allow_pickle=True)
    if sequences_np.shape != masks_np.shape:
        raise ValueError(
            f"sequence/mask shape mismatch: {sequences_np.shape} vs {masks_np.shape}"
        )
    genes, sequences, masks = _keep_genes_with_go(
        ppi_genes, sequences_np, masks_np, names
    )
    ppi_edge_index = _edge_index(genes, ppi_pairs)
    multiomics = _load_multiomics(data_dir / "feature/multiomics_features.tsv", genes)
    labels, label_mask = _load_labels(
        data_dir / "label/pancan_genelist_for_train.tsv", genes
    )
    n_labeled = int(label_mask.sum())
    n_positive = int(((labels > 0.5) & (label_mask > 0.5)).sum())
    print(
        f"genes={len(genes)} labeled={n_labeled} positive={n_positive} "
        f"ppi_undirected_edges={ppi_edge_index.size(1) // 2}",
        flush=True,
    )
    empty = torch.zeros(2, 0, dtype=torch.long)
    return IFSoTData(
        genes=genes,
        sequences=sequences,
        masks=masks,
        labels=labels,
        label_mask=label_mask,
        embeddings=torch.zeros(1, 1),
        graphs=OmicsGraphs(
            multiomics=multiomics,
            ppi_edge_index=ppi_edge_index,
            go_index=empty,
            term_edge_index=empty,
            n_terms=0,
        ),
    )


def _keep_genes_with_go(genes, sequences_np, masks_np, names):
    name_to_row = {str(name): i for i, name in enumerate(names)}
    kept = []
    seq_rows = []
    mask_rows = []
    for gene in genes:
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
        raise ValueError("no PPI gene has a GO annotation")
    return (
        kept,
        torch.as_tensor(np.stack(seq_rows), dtype=torch.long),
        torch.as_tensor(np.stack(mask_rows), dtype=torch.bool),
    )


def _load_multiomics(path: Path, genes: Sequence[str]) -> torch.Tensor:
    frame = pd.read_csv(path, sep="\t")
    values = frame.iloc[:, 1:].to_numpy(dtype=np.float32)
    if values.shape[1] == 0:
        raise ValueError(f"multiomics table has no feature columns: {path}")
    by_gene = {
        str(gene): row for gene, row in zip(frame.iloc[:, 0].astype(str), values)
    }
    matrix = np.zeros((len(genes), values.shape[1]), dtype=np.float32)
    missing = 0
    for i, gene in enumerate(genes):
        row = by_gene.get(gene)
        if row is None:
            missing += 1
            continue
        matrix[i] = row
    print(f"multiomics={values.shape[1]} missing={missing}")
    return torch.tensor(matrix)


def _read_ppi(path: Path):
    frame = pd.read_csv(path, sep="\t", usecols=["partner1", "partner2"])
    genes = []
    seen = set()
    pairs = []
    for gene_a, gene_b in frame.itertuples(index=False):
        gene_a, gene_b = str(gene_a), str(gene_b)
        for gene in (gene_a, gene_b):
            if gene not in seen:
                seen.add(gene)
                genes.append(gene)
        if gene_a != gene_b:
            pairs.append((gene_a, gene_b))
    if not genes or not pairs:
        raise ValueError(f"PPI file has no nodes or edges: {path}")
    return genes, pairs


def _edge_index(genes: Sequence[str], pairs) -> torch.Tensor:
    index = {gene: i for i, gene in enumerate(genes)}
    undirected = set()
    for gene_a, gene_b in pairs:
        i = index.get(gene_a)
        j = index.get(gene_b)
        if i is None or j is None or i == j:
            continue
        if i > j:
            i, j = j, i
        undirected.add((i, j))
    if not undirected:
        raise ValueError("no PPI edges remain after dropping genes without GO terms")
    src = []
    dst = []
    for i, j in undirected:
        src.extend((i, j))
        dst.extend((j, i))
    return torch.tensor([src, dst], dtype=torch.long)


def _obo_data_version(path: Path) -> str:
    with path.open() as handle:
        for raw in handle:
            line = raw.strip()
            if line.startswith("data-version:"):
                return line.split(":", 1)[1].strip()
            if line.startswith("[Term]"):
                break
    raise ValueError(f"no data-version header in {path}")


def _ensure_go_obo(data_dir: Path) -> Path:
    full = data_dir / "raw" / "go.obo"
    version = _obo_data_version(full)
    if version != EXPECTED_OBO_VERSION:
        raise ValueError(f"{full} is {version}, expected {EXPECTED_OBO_VERSION}")
    return full


def _parse_go_obo(path: Path) -> tuple[set[str], dict[str, str], list[tuple[str, str]]]:
    """Live GO terms, alt/obsolete maps, and raw (src, dst) GO: edges."""
    live: set[str] = set()
    canonical: dict[str, str] = {}
    raw_edges: list[tuple[str, str]] = []
    in_term = False
    term_id = None
    obsolete = False
    replaced = None
    alts: list[str] = []
    neighbors: list[str] = []

    def commit() -> None:
        if term_id is None or not term_id.startswith("GO:"):
            return
        primary = replaced if obsolete and replaced is not None else term_id
        if not obsolete:
            live.add(term_id)
            for neighbor in neighbors:
                raw_edges.append((term_id, neighbor))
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
                alts = []
                neighbors = []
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
            elif line.startswith("alt_id:"):
                alts.append(line.split()[1])
            elif line.startswith("is_obsolete:"):
                obsolete = line.split(":", 1)[1].strip().lower() == "true"
            elif line.startswith("replaced_by:"):
                replaced = line.split()[1]
            elif line.startswith("is_a:"):
                other = line.split()[1]
                if other.startswith("GO:"):
                    neighbors.append(other)
            elif line.startswith("relationship:"):
                parts = line.split()
                if len(parts) >= 3 and parts[2].startswith("GO:"):
                    neighbors.append(parts[2])
        commit()
    return live, canonical, raw_edges


def _resolve_term(term: str, live: set[str], canonical: dict[str, str]) -> str | None:
    seen: set[str] = set()
    current = term
    while current in canonical and current not in seen:
        seen.add(current)
        current = canonical[current]
    if current in live:
        return current
    return None


def _term_graph(
    sequences: torch.Tensor,
    masks: torch.Tensor,
    vocab: dict[str, int],
    obo_path: Path,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
    """Induced undirected GO graph on terms annotated to the prediction genes."""
    live, canonical, raw_edges = _parse_go_obo(obo_path)
    if not live:
        raise ValueError(f"no live GO terms in {obo_path}")

    token_to_go = {idx: term for term, idx in vocab.items()}
    gene_ids = torch.arange(sequences.size(0)).unsqueeze(1).expand_as(sequences)[masks]
    token_ids = sequences[masks]
    raw_pairs: list[tuple[int, str]] = []
    annotated: set[str] = set()
    dropped = 0
    for gene, token in zip(gene_ids.tolist(), token_ids.tolist()):
        if token in (PAD_ID, UNK_ID):
            continue
        term = token_to_go.get(int(token))
        if term is None or not term.startswith("GO:"):
            dropped += 1
            continue
        resolved = _resolve_term(term, live, canonical)
        if resolved is None:
            dropped += 1
            continue
        raw_pairs.append((int(gene), resolved))
        annotated.add(resolved)
    if not annotated:
        raise ValueError("GO sequences produced no gene-term edges on go.obo")

    nodes = sorted(annotated)
    graph_id = {term: i for i, term in enumerate(nodes)}
    go_index = torch.tensor(
        [
            [gene for gene, term in raw_pairs],
            [graph_id[term] for _, term in raw_pairs],
        ],
        dtype=torch.long,
    )

    undirected: set[tuple[int, int]] = set()
    for src_term, dst_term in raw_edges:
        src = _resolve_term(src_term, live, canonical)
        dst = _resolve_term(dst_term, live, canonical)
        if src is None or dst is None or src == dst:
            continue
        if src not in graph_id or dst not in graph_id:
            continue
        i, j = graph_id[src], graph_id[dst]
        if i > j:
            i, j = j, i
        undirected.add((i, j))
    if not undirected:
        raise ValueError("no go.obo edges remain between annotated terms")
    src: list[int] = []
    dst: list[int] = []
    for i, j in undirected:
        src.extend((i, j))
        dst.extend((j, i))
    term_edge_index = torch.tensor([src, dst], dtype=torch.long)
    return go_index, term_edge_index, len(nodes), len(annotated), dropped


def _load_term_embeddings(path: Path, vocab: dict[str, int]) -> torch.Tensor:
    with path.open("rb") as handle:
        raw = pickle.load(handle)
    if not raw:
        raise ValueError(f"empty term embedding file: {path}")
    width = len(next(iter(raw.values())))
    matrix = np.zeros((len(vocab), width), dtype=np.float32)
    for term, idx in vocab.items():
        if term in ("<PAD>", "<UNK>"):
            continue
        vector = raw.get(term)
        if vector is not None:
            matrix[idx] = np.asarray(vector, dtype=np.float32)
    return torch.tensor(matrix)


def _load_labels(path: Path, genes: Sequence[str]):
    frame = pd.read_csv(path, sep="\t")
    gene_col, label_col = frame.columns[:2]
    label_map = dict(zip(frame[gene_col].astype(str), frame[label_col].astype(float)))
    labels = np.zeros(len(genes), dtype=np.float32)
    mask = np.zeros(len(genes), dtype=np.float32)
    for i, gene in enumerate(genes):
        if gene not in label_map:
            continue
        labels[i] = float(label_map[gene])
        mask[i] = 1.0
    if int(mask.sum()) == 0:
        raise ValueError(f"no labeled genes in {path}")
    return torch.tensor(labels), torch.tensor(mask)
