"""Multi-omics and gene function encoders."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

from ifsot.utils import settings

from .dataset import OmicsGraphs

_encoders = settings("ifsot")["encoders"]
HIDDEN = _encoders["hidden"]
DROP_GRAPH = _encoders["drop_graph"]
DROP_SEQ = _encoders["drop_seq"]
NHEAD = _encoders["nhead"]
TRANSFORMER_LAYERS = _encoders["transformer_layers"]
DIM_FF = _encoders["dim_ff"]


class _FrozenTable(nn.Module):
    """Fixed lookup. Left out of checkpoints; rebuild it from the source tensor."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.register_buffer("weight", weight, persistent=False)

    def forward(self, index: torch.Tensor) -> torch.Tensor:
        return self.weight[index]


class MultiomicsEncoder(nn.Module):
    """PPI-GO-PPI (`full`) or two PPI hops (`ppi`)."""

    def __init__(self, n_omics: int, n_terms: int, route: str = "full"):
        super().__init__()
        if route not in {"full", "ppi"}:
            raise ValueError(f"unknown ME route: {route}")
        dim = HIDDEN
        self.route = route
        self.n_terms = n_terms
        self.proj = nn.Linear(n_omics, dim)
        self.ppi_1 = SAGEConv(dim, dim, root_weight=False)
        self.ppi_2 = SAGEConv(dim, dim, root_weight=False)
        self.norm_ppi_1 = nn.LayerNorm(dim)
        self.norm_ppi_2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(DROP_GRAPH)
        if route == "full":
            self.go_conv = SAGEConv(dim, dim, root_weight=False)
            self.norm_go = nn.LayerNorm(dim)

    def forward(self, gene_indices: torch.Tensor, graphs: OmicsGraphs) -> torch.Tensor:
        hidden = self.proj(graphs.multiomics)
        hidden = (
            self._full(hidden, graphs)
            if self.route == "full"
            else self._ppi(hidden, graphs)
        )
        return hidden[gene_indices]

    def _residual(
        self,
        hidden: torch.Tensor,
        conv: SAGEConv,
        norm: nn.LayerNorm,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        return norm(hidden + self.drop(F.relu(conv(hidden, edge_index))))

    def _ppi(self, x: torch.Tensor, graphs: OmicsGraphs) -> torch.Tensor:
        gene_ppi = self._residual(x, self.ppi_1, self.norm_ppi_1, graphs.ppi_edge_index)
        return self._residual(
            gene_ppi, self.ppi_2, self.norm_ppi_2, graphs.ppi_edge_index
        )

    def _full(self, x: torch.Tensor, graphs: OmicsGraphs) -> torch.Tensor:
        gene_ppi = self._residual(x, self.ppi_1, self.norm_ppi_1, graphs.ppi_edge_index)

        gene_ids = graphs.go_index[0].long()
        term_ids = graphs.go_index[1].long()
        term_h = x.new_zeros(self.n_terms, x.size(1))
        term_h.index_add_(0, term_ids, gene_ppi[gene_ids])
        term_count = x.new_zeros(self.n_terms)
        term_count.index_add_(0, term_ids, torch.ones_like(term_ids, dtype=x.dtype))
        term_h = term_h / term_count.clamp(min=1).unsqueeze(-1)
        term_h = self._residual(
            term_h, self.go_conv, self.norm_go, graphs.term_edge_index
        )

        gene_from_term = torch.zeros_like(gene_ppi)
        gene_from_term.index_add_(0, gene_ids, term_h[term_ids])
        gene_count = x.new_zeros(x.size(0))
        gene_count.index_add_(0, gene_ids, torch.ones_like(gene_ids, dtype=x.dtype))
        gene_from_term = gene_from_term / gene_count.clamp(min=1).unsqueeze(-1)
        return self._residual(
            gene_ppi + gene_from_term,
            self.ppi_2,
            self.norm_ppi_2,
            graphs.ppi_edge_index,
        )


class FunctionEncoder(nn.Module):
    """Contextualize GO terms, then pool with cross-attention or a masked mean."""

    def __init__(self, embeddings: torch.Tensor, max_seq_len: int, pool: str = "cross"):
        super().__init__()
        if pool not in {"cross", "mean"}:
            raise ValueError(f"unknown GFE pool: {pool}")
        self.pool = pool
        self.max_seq_len = max_seq_len
        self.embed = _FrozenTable(embeddings)
        self.proj = nn.Linear(embeddings.shape[1], HIDDEN)
        self.pos_embed = nn.Embedding(max_seq_len, HIDDEN)
        self.pos_drop = nn.Dropout(DROP_SEQ)
        layer = nn.TransformerEncoderLayer(
            d_model=HIDDEN,
            nhead=NHEAD,
            dim_feedforward=DIM_FF,
            dropout=DROP_SEQ,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=TRANSFORMER_LAYERS,
            enable_nested_tensor=False,
        )
        if pool == "cross":
            self.attn = nn.MultiheadAttention(
                HIDDEN,
                num_heads=NHEAD,
                dropout=DROP_SEQ,
                batch_first=True,
            )

    def forward(
        self,
        sequences: torch.Tensor,
        masks: torch.Tensor,
        gene: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        terms = self._contextualize(sequences, masks)
        if self.pool == "mean":
            weights = masks.float()
            weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1)
            pooled = (terms * weights.unsqueeze(-1)).sum(dim=1)
            return pooled, weights
        if gene is None:
            raise ValueError("cross-attention pooling needs a gene query")
        pooled, attn_weights = self.attn(
            gene.unsqueeze(1),
            terms,
            terms,
            need_weights=True,
            key_padding_mask=~masks,
        )
        return pooled.squeeze(1), attn_weights.squeeze(1)

    def _contextualize(
        self, sequences: torch.Tensor, masks: torch.Tensor
    ) -> torch.Tensor:
        if sequences.size(1) > self.max_seq_len:
            raise ValueError(
                f"sequence length {sequences.size(1)} exceeds max_seq_len={self.max_seq_len}"
            )
        hidden = self.proj(self.embed(sequences))
        positions = torch.arange(sequences.size(1), device=hidden.device)
        hidden = hidden + self.pos_embed(positions).unsqueeze(0)
        hidden = hidden.masked_fill(~masks.unsqueeze(-1), 0.0)
        hidden = self.pos_drop(hidden)
        hidden = hidden.masked_fill(~masks.unsqueeze(-1), 0.0)
        return self.transformer(hidden, src_key_padding_mask=~masks)
