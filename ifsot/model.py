"""IFSoT: multi-omics encoder, function encoder, scalar-gated fusion.

The omics encoder runs PPI → GO-term pool → undirected GO SAGE → gene pool →
PPI. Its gene vector is the query that aggregates Transformer-contextualized
GO term states. A scalar gate mixes the two representations into one head.
Ablations share these blocks and switch ME route, GFE pooling, and fusion.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ifsot.utils import settings

from .dataset import OmicsGraphs
from .encoders import HIDDEN, FunctionEncoder, MultiomicsEncoder

_head = settings("ifsot")["head"]
HEAD_HIDDEN = _head["head_hidden"]
DROP_HEAD = _head["drop_head"]
VARIANTS = (
    "full",
    "no_cross_attn",
    "no_go_prop",
    "gfe_only",
    "me_only",
    "ppi_only",
)


class PredictionHead(nn.Module):
    def __init__(self, input_dim: int = HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, HEAD_HIDDEN),
            nn.ReLU(),
            nn.Dropout(DROP_HEAD),
            nn.Linear(HEAD_HIDDEN, 1),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.net(hidden)


class GatedFusion(nn.Module):
    """Gene-specific scalar gate. Larger alpha weights the function encoder."""

    def __init__(self):
        super().__init__()
        self.norm_function = nn.LayerNorm(HIDDEN)
        self.norm_gene = nn.LayerNorm(HIDDEN)
        self.gate = nn.Sequential(
            nn.Linear(HIDDEN * 2, HEAD_HIDDEN),
            nn.ReLU(),
            nn.Linear(HEAD_HIDDEN, 1),
        )

    def forward(
        self,
        function_emb: torch.Tensor,
        gene_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        function_emb = self.norm_function(function_emb)
        gene_emb = self.norm_gene(gene_emb)
        alpha = torch.sigmoid(self.gate(torch.cat([function_emb, gene_emb], dim=-1)))
        fused = alpha * function_emb + (1.0 - alpha) * gene_emb
        return fused, alpha


class IFSoT(nn.Module):
    def __init__(
        self,
        embeddings: torch.Tensor,
        max_seq_len: int,
        *,
        n_omics: int,
        n_terms: int,
        variant: str = "full",
    ):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant}; expected one of {VARIANTS}")
        self.variant = variant
        me_route = "ppi" if variant in {"no_go_prop", "ppi_only"} else "full"
        gfe_pool = "mean" if variant in {"no_cross_attn", "gfe_only"} else "cross"
        self.use_me = variant != "gfe_only"
        self.use_gfe = variant not in {"me_only", "ppi_only"}
        self.use_fusion = variant in {"full", "no_cross_attn", "no_go_prop"}
        if self.use_me:
            self.me = MultiomicsEncoder(n_omics, n_terms, route=me_route)
        if self.use_gfe:
            self.gfe = FunctionEncoder(embeddings, max_seq_len, pool=gfe_pool)
        if self.use_fusion:
            self.fusion = GatedFusion()
        self.head = PredictionHead()

    def forward(self, batch: dict, graphs: OmicsGraphs) -> dict:
        gene = None
        function_emb = None
        term_scores = None
        if self.use_me:
            gene = self.me(batch["gene_indices"], graphs)
        if self.use_gfe:
            function_emb, term_scores = self.gfe(
                batch["sequences"],
                batch["masks"],
                gene,
            )
        if self.use_fusion:
            fused, alpha = self.fusion(function_emb, gene)
        elif self.use_gfe:
            fused = function_emb
            alpha = fused.new_ones(fused.size(0), 1)
        else:
            fused = gene
            alpha = fused.new_zeros(fused.size(0), 1)
        if term_scores is None:
            term_scores = fused.new_zeros(fused.size(0), batch["masks"].size(1))
        return {
            "cancer": self.head(fused),
            "term_scores": term_scores,
            "alpha": alpha,
        }
