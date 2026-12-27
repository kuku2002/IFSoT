"""PyTorch MODIG on the IFSoT gene universe.

Architecture follows zjupgx/modig: a shared two-layer GAT encoder, self-attention
residual mixing, then a scalar attention over views. Two view sets:

- ``ppi_go``: STRING PPI and MODIG GO semantic similarity
- ``full``: official five graphs (PPI, GO, expression, sequence, pathway)

PPI is IFSoT's STRING graph. The other views come from MODIG similarity
matrices, thresholded and mapped onto IFSoT genes. Node features are IFSoT
multi-omics, same as the EMOGI/HGDC ports.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from torch_geometric.nn import GATConv

from ifsot.dataset import load_universe
from ifsot.metrics import auroc_auprc, macro_by_term_count, mean_std
from ifsot.utils import settings

_modig = settings("baselines")["modig"]
HIDDEN1 = _modig["hidden1"]
HIDDEN2 = _modig["hidden2"]
DROPOUT = _modig["dropout"]
THR_GO = _modig["thr_go"]
THR_EXP = _modig["thr_exp"]
THR_SEQ = _modig["thr_seq"]
THR_PATH = _modig["thr_path"]
ATTN_ALPHA = _modig["attn_alpha"]

ROOT = Path(__file__).resolve().parents[1]
MODIG_DATA = ROOT / "data" / "raw" / "modig"
CACHE_DIR = ROOT / "data" / "processed"

SIM_FILES = {
    "go": ("simmatrix/GOSemSim_matrix.csv", THR_GO),
    "exp": ("simmatrix/expsim_matrix.csv", THR_EXP),
    "seq": ("simmatrix/seqsim_rrbs_matrix.csv", THR_SEQ),
    "path": ("simmatrix/pathsim_matrix.csv", THR_PATH),
}
VIEWSETS = {
    "ppi_go": ("ppi", "go"),
    "full": ("ppi", "go", "exp", "seq", "path"),
}


@dataclass
class MODIGGraphs:
    x: torch.Tensor
    views: tuple[torch.Tensor, ...]

    def to(self, device: torch.device) -> "MODIGGraphs":
        return MODIGGraphs(
            self.x.to(device),
            tuple(edge_index.to(device) for edge_index in self.views),
        )


class Attention(nn.Module):
    def __init__(self, in_size: int, hidden_size: int = 16):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(in_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1, bias=False),
        )

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weight = self.project(hidden)
        beta = torch.softmax(weight, dim=1)
        return (beta * hidden).sum(1), beta


class ScaledDotProductAttention(nn.Module):
    def __init__(self, scale: float):
        super().__init__()
        self.scale = scale

    def forward(self, query, key, value, mask=None):
        score = torch.matmul(query, key.transpose(-2, -1)) / self.scale
        if mask is not None:
            score = score.masked_fill(mask, -np.inf)
        attn = torch.softmax(score, dim=1)
        return attn, torch.matmul(attn, value)


class MultiHeadAttention(nn.Module):
    def __init__(self, n_head: int, d_k: int, d_v: int, d_o: int):
        super().__init__()
        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v
        self.fc_q = nn.Linear(d_k, n_head * d_k)
        self.fc_k = nn.Linear(d_k, n_head * d_k)
        self.fc_v = nn.Linear(d_v, n_head * d_v)
        self.attention = ScaledDotProductAttention(scale=float(d_k) ** 0.5)
        self.fc_o = nn.Linear(n_head * d_v, d_o)

    def forward(self, query, key, value, mask=None):
        n_q, n_k, n_v = query.size(0), key.size(0), value.size(0)
        query = (
            self.fc_q(query)
            .view(n_q, self.n_head, self.d_k)
            .permute(1, 0, 2)
            .contiguous()
        )
        key = (
            self.fc_k(key)
            .view(n_k, self.n_head, self.d_k)
            .permute(1, 0, 2)
            .contiguous()
        )
        value = (
            self.fc_v(value)
            .view(n_v, self.n_head, self.d_v)
            .permute(1, 0, 2)
            .contiguous()
        )
        query = query.view(-1, n_q, self.d_k)
        key = key.view(-1, n_k, self.d_k)
        value = value.view(-1, n_v, self.d_v)
        if mask is not None:
            mask = mask.repeat(self.n_head, 1, 1)
        _, output = self.attention(query, key, value, mask=mask)
        output = output.view(self.n_head, n_q, self.d_v).permute(0, 1, 2).contiguous()
        return self.fc_o(output.view(n_q, -1))


class SelfAttention(nn.Module):
    def __init__(self, n_head: int, d_k: int, d_v: int, d_x: int, d_o: int):
        super().__init__()
        self.wq = nn.Parameter(torch.Tensor(d_x, d_k))
        self.wk = nn.Parameter(torch.Tensor(d_x, d_k))
        self.wv = nn.Parameter(torch.Tensor(d_x, d_v))
        self.mha = MultiHeadAttention(n_head=n_head, d_k=d_k, d_v=d_v, d_o=d_o)
        self.init_parameters()

    def init_parameters(self):
        for param in self.parameters():
            stdv = 1.0 / np.power(param.size(-1), 0.5)
            param.data.uniform_(-stdv, stdv)

    def forward(self, hidden: torch.Tensor, mask=None) -> torch.Tensor:
        query = torch.matmul(hidden, self.wq)
        key = torch.matmul(hidden, self.wk)
        value = torch.matmul(hidden, self.wv)
        return self.mha(query, key, value, mask=mask)


class Gat_En(nn.Module):
    def __init__(self, nfeat: int, hidden_size: int, out: int, dropout: float):
        super().__init__()
        self.gat1 = GATConv(nfeat, hidden_size, heads=3, dropout=dropout)
        self.gat2 = GATConv(3 * hidden_size, out, heads=1, concat=True, dropout=dropout)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.elu(self.gat1(x, edge_index))
        x = F.dropout(x, self.dropout, training=self.training)
        return F.elu(self.gat2(x, edge_index))


class MODIG(nn.Module):
    def __init__(
        self,
        nfeat: int,
        hidden_size1: int = HIDDEN1,
        hidden_size2: int = HIDDEN2,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.view_gnn = Gat_En(nfeat, hidden_size1, hidden_size2, dropout)
        self.self_attn = SelfAttention(
            n_head=1,
            d_k=64,
            d_v=32,
            d_x=hidden_size2,
            d_o=hidden_size2,
        )
        self.attn = Attention(hidden_size2)
        self.mlp = nn.Linear(hidden_size2, 1)

    def forward(self, graphs: MODIGGraphs) -> torch.Tensor:
        embs = [self.view_gnn(graphs.x, edge) for edge in graphs.views]
        fused = [
            ATTN_ALPHA * self.self_attn(emb) + (1.0 - ATTN_ALPHA) * emb for emb in embs
        ]
        hidden, _ = self.attn(torch.stack(fused, dim=1))
        return self.mlp(hidden)


def load_modig_graphs(
    genes: list[str],
    ppi_edge_index: torch.Tensor,
    features: torch.Tensor,
    *,
    viewset: str = "ppi_go",
    data_dir: Path | None = None,
    cache_path: Path | None = None,
) -> MODIGGraphs:
    if viewset not in VIEWSETS:
        raise ValueError(
            f"unknown view set {viewset}; expected one of {tuple(VIEWSETS)}"
        )
    view_names = VIEWSETS[viewset]
    sim_files = {name: SIM_FILES[name] for name in view_names if name != "ppi"}
    data_dir = Path(data_dir) if data_dir is not None else MODIG_DATA
    cache_path = (
        Path(cache_path)
        if cache_path is not None
        else CACHE_DIR / f"modig_views_{viewset}.pt"
    )
    sources = {name: data_dir / relative for name, (relative, _) in sim_files.items()}
    cached = _load_cache(cache_path, genes, sim_files)
    if cached is None:
        missing = [name for name, path in sources.items() if not path.exists()]
        if missing:
            raise FileNotFoundError(
                f"no MODIG cache at {cache_path} and missing matrices: {missing}"
            )
        print(f"building MODIG {viewset} similarity views...", flush=True)
        cached = {}
        for name, (relative, threshold) in sim_files.items():
            path = sources[name]
            print(f"  {name} {path.name} thr={threshold}", flush=True)
            edge_index, n_overlap = _similarity_edges(path, genes, threshold)
            cached[name] = edge_index
            print(
                f"  {name}: overlap={n_overlap}/{len(genes)} "
                f"undirected_edges={edge_index.size(1) // 2}",
                flush=True,
            )
        _save_cache(cache_path, genes, sim_files, cached)
    views = []
    for name in view_names:
        if name == "ppi":
            views.append(ppi_edge_index.long())
        else:
            views.append(cached[name].long())
    print(
        f"viewset={viewset} "
        + " ".join(
            f"{name}_edges={edge.size(1)}" for name, edge in zip(view_names, views)
        ),
        flush=True,
    )
    return MODIGGraphs(x=features.float(), views=tuple(views))


def _load_cache(cache_path: Path, genes: list[str], sim_files: dict):
    if not cache_path.exists():
        return None
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    expected_thr = {name: thr for name, (_, thr) in sim_files.items()}
    if payload.get("genes") != list(genes) or payload.get("thresholds") != expected_thr:
        return None
    if any(name not in payload for name in sim_files):
        return None
    return {name: payload[name] for name in sim_files}


def _save_cache(
    cache_path: Path, genes: list[str], sim_files: dict, edges: dict
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "genes": list(genes),
        "thresholds": {name: thr for name, (_, thr) in sim_files.items()},
    }
    payload.update(edges)
    torch.save(payload, cache_path)


def _similarity_edges(
    path: Path,
    genes: list[str],
    threshold: float,
) -> tuple[torch.Tensor, int]:
    gene_index = {gene: i for i, gene in enumerate(genes)}
    with path.open() as handle:
        header = handle.readline().rstrip("\n").split("\t")
    col_genes = [str(name) for name in header[1:]]
    keep_pos = [i for i, name in enumerate(col_genes) if name in gene_index]
    if not keep_pos:
        raise ValueError(f"no IFSoT genes found in {path}")
    keep_names = [col_genes[i] for i in keep_pos]
    mapped_cols = np.array([gene_index[name] for name in keep_names], dtype=np.int64)
    usecols = [0] + [i + 1 for i in keep_pos]
    dtypes = {name: np.float32 for name in keep_names}
    src_chunks = []
    dst_chunks = []
    overlap = set()
    for chunk in pd.read_csv(
        path,
        sep="\t",
        index_col=0,
        usecols=usecols,
        chunksize=800,
        dtype=dtypes,
        keep_default_na=False,
    ):
        row_names = [str(name) for name in chunk.index]
        keep_row = [name in gene_index for name in row_names]
        if not any(keep_row):
            continue
        sub = chunk.iloc[keep_row]
        row_ids = np.array(
            [gene_index[str(name)] for name in sub.index],
            dtype=np.int64,
        )
        overlap.update(int(i) for i in row_ids)
        values = sub.to_numpy(dtype=np.float32, copy=False)
        ii, jj = np.nonzero(values >= threshold)
        if ii.size == 0:
            continue
        src = row_ids[ii]
        dst = mapped_cols[jj]
        keep = src != dst
        if keep.any():
            src_chunks.append(src[keep])
            dst_chunks.append(dst[keep])
    if not src_chunks:
        return torch.zeros(2, 0, dtype=torch.long), len(overlap)
    src = np.concatenate(src_chunks)
    dst = np.concatenate(dst_chunks)
    low = np.minimum(src, dst)
    high = np.maximum(src, dst)
    pairs = np.unique(np.stack([low, high], axis=1), axis=0)
    src = np.concatenate([pairs[:, 0], pairs[:, 1]])
    dst = np.concatenate([pairs[:, 1], pairs[:, 0]])
    edge_index = torch.from_numpy(np.stack([src, dst]).astype(np.int64))
    return edge_index, len(overlap)


LR = _modig["lr"]
WEIGHT_DECAY = _modig["weight_decay"]
POS_WEIGHT = _modig["pos_weight"]
EPOCHS = _modig["epochs"]
PATIENCE = _modig["patience"]
ROUNDS = _modig["rounds"]
FOLDS = _modig["folds"]
BASE_SEED = _modig["base_seed"]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_epoch(model, graphs, train_idx, labels, criterion, optimizer) -> float:
    model.train()
    optimizer.zero_grad()
    logits = model(graphs).squeeze(-1)
    loss = criterion(logits[train_idx], labels[train_idx])
    loss.backward()
    optimizer.step()
    return float(loss)


@torch.no_grad()
def evaluate(model, graphs, indices, labels):
    model.eval()
    logits = model(graphs).squeeze(-1)[indices]
    y_score = torch.sigmoid(logits).cpu().numpy()
    y_true = labels[indices].cpu().numpy()
    auroc, auprc = auroc_auprc(y_true, y_score)
    return auroc, auprc, indices.detach().cpu().numpy(), y_true, y_score


def run(
    viewset: str,
    epochs: int,
    rounds: int,
    folds: int,
    device: torch.device,
    out_dir: Path,
) -> None:
    data = load_universe()
    graphs = load_modig_graphs(
        data.genes,
        data.graphs.ppi_edge_index,
        data.graphs.multiomics,
        viewset=viewset,
    ).to(device)
    labels = data.labels.to(device)
    labeled = data.labeled_indices()
    y = data.labels[labeled].numpy()
    term_counts_all = data.masks.sum(dim=1).numpy()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    epoch_rows = []
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(POS_WEIGHT, dtype=torch.float32, device=device),
    )

    for repeat in range(1, rounds + 1):
        seed = BASE_SEED + repeat - 1
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        for fold, (train_pos, val_pos) in enumerate(
            splitter.split(labeled, y), start=1
        ):
            train_idx = torch.tensor(
                [labeled[i] for i in train_pos],
                dtype=torch.long,
                device=device,
            )
            val_idx = torch.tensor(
                [labeled[i] for i in val_pos],
                dtype=torch.long,
                device=device,
            )
            train_seed = seed + fold
            set_seed(train_seed)
            model = MODIG(
                graphs.x.size(1),
                hidden_size1=HIDDEN1,
                hidden_size2=HIDDEN2,
                dropout=DROPOUT,
            ).to(device)
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=LR,
                weight_decay=WEIGHT_DECAY,
            )
            print(
                f"views={viewset} round {repeat}/{rounds} fold {fold}/{folds} "
                f"seed={train_seed} pos_weight={POS_WEIGHT:.1f}",
                flush=True,
            )
            best = {
                "epoch": 0,
                "auroc": -1.0,
                "auprc": -1.0,
                "state": None,
                "gene_idx": None,
                "y_val": None,
                "scores": None,
            }
            for epoch in range(1, epochs + 1):
                loss = train_epoch(
                    model, graphs, train_idx, labels, criterion, optimizer
                )
                auroc, auprc, gene_idx, y_val, scores = evaluate(
                    model,
                    graphs,
                    val_idx,
                    labels,
                )
                epoch_rows.append(
                    {
                        "repeat": repeat,
                        "fold": fold,
                        "split_seed": seed,
                        "epoch": epoch,
                        "loss": loss,
                        "auroc": auroc,
                        "auprc": auprc,
                    }
                )
                improved = auprc > best["auprc"] or (
                    auprc == best["auprc"] and auroc > best["auroc"]
                )
                if improved:
                    best = {
                        "epoch": epoch,
                        "auroc": auroc,
                        "auprc": auprc,
                        "state": {
                            key: value.detach().cpu().clone()
                            for key, value in model.state_dict().items()
                        },
                        "gene_idx": gene_idx,
                        "y_val": y_val,
                        "scores": scores,
                    }
                print(
                    f"  epoch {epoch:04d} loss={loss:.4f} "
                    f"AUROC={auroc:.4f} AUPRC={auprc:.4f} best@{best['epoch']:04d} "
                    f"AUROC={best['auroc']:.4f} AUPRC={best['auprc']:.4f}",
                    flush=True,
                )
                if epoch - best["epoch"] >= PATIENCE:
                    print(f"  early stop at epoch {epoch:04d}", flush=True)
                    break
            if best["state"] is None:
                raise RuntimeError("no validation checkpoint was stored")
            fold_dir = out_dir / f"round_{repeat:02d}_seed_{seed}" / f"fold_{fold:02d}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"state_dict": best["state"], "epoch": best["epoch"]},
                fold_dir / "model.pt",
            )
            pd.DataFrame(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "gene_idx": best["gene_idx"],
                    "gene": [data.genes[int(i)] for i in best["gene_idx"]],
                    "label": best["y_val"],
                    "score": best["scores"],
                    "go_count": term_counts_all[best["gene_idx"]],
                }
            ).to_csv(
                fold_dir / "validation_predictions.tsv",
                sep="\t",
                index=False,
                float_format="%.17g",
            )
            macro = macro_by_term_count(
                best["y_val"],
                best["scores"],
                term_counts_all[best["gene_idx"]],
            )
            rows.append(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "split_seed": seed,
                    "train_seed": train_seed,
                    "best_epoch": best["epoch"],
                    "auroc": best["auroc"],
                    "auprc": best["auprc"],
                    "macro_auroc": macro["macro_auroc"],
                    "macro_auprc": macro["macro_auprc"],
                    "n_bins_valid": macro["n_bins_valid"],
                }
            )

    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "fold_metrics.tsv", sep="\t", index=False)
    pd.DataFrame(epoch_rows).to_csv(
        out_dir / "epoch_metrics.tsv", sep="\t", index=False
    )
    auroc_mean, auroc_std = mean_std(frame["auroc"])
    auprc_mean, auprc_std = mean_std(frame["auprc"])
    summary = {
        "model": f"modig_{viewset}",
        "views": list(VIEWSETS[viewset]),
        "hidden": [HIDDEN1, HIDDEN2],
        "dropout": DROPOUT,
        "pos_weight": POS_WEIGHT,
        "rounds": rounds,
        "folds": folds,
        "epochs": epochs,
        "patience": PATIENCE,
        "n_models": len(rows),
        "auroc_mean": auroc_mean,
        "auroc_std": auroc_std,
        "auprc_mean": auprc_mean,
        "auprc_std": auprc_std,
        "macro_auroc_mean": float(frame["macro_auroc"].mean()),
        "macro_auroc_std": mean_std(frame["macro_auroc"])[1],
        "macro_auprc_mean": float(frame["macro_auprc"].mean()),
        "macro_auprc_std": mean_std(frame["macro_auprc"])[1],
        "macro_min_bin_size": 8,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"views={viewset} AUROC={auroc_mean:.4f}±{auroc_std:.4f} "
        f"AUPRC={auprc_mean:.4f}±{auprc_std:.4f} "
        f"macro AUROC={summary['macro_auroc_mean']:.4f}±{summary['macro_auroc_std']:.4f} "
        f"macro AUPRC={summary['macro_auprc_mean']:.4f}±{summary['macro_auprc_std']:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train MODIG on the IFSoT 10x5 protocol"
    )
    parser.add_argument("--views", required=True, choices=tuple(VIEWSETS))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--folds", type=int, default=FOLDS)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    out_dir = (
        args.out_dir
        if args.out_dir is not None
        else ROOT / "results" / f"modig-{args.views}-10x5CV"
    )
    run(
        args.views,
        args.epochs,
        args.rounds,
        args.folds,
        torch.device(args.device),
        out_dir,
    )


if __name__ == "__main__":
    main()
