#!/usr/bin/env python3
"""Use CGC v101 positives for training and validation. Reserve later additions for testing.

Compare IFSoT, EMOGI, and HGDC on identical historical splits. Exclude all
v104 members from the reference negatives. Rank genes outside v101 separately.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines import emogi as emogi_train
from baselines import hgdc as hgdc_train
from ifsot.dataset import DATA_DIR, _Genes, _collate
from baselines.emogi import DROPOUT as EMOGI_DROP
from baselines.emogi import HIDDEN as EMOGI_HIDDEN
from baselines.emogi import EMOGI
from baselines.hgdc import HIDDEN as HGDC_HIDDEN
from baselines.hgdc import HGDC, HGDCGraphs, ppr_auxiliary
from ifsot.metrics import (
    auroc_auprc,
    average_ranks_desc,
    expected_topk_hits,
    macro_by_term_count,
    mean_std,
)
from ifsot.model import IFSoT
from ifsot.temporal_data import TEMPORAL_PROCESSED, load_temporal_dataset

LABEL_DIR = DATA_DIR / "label"
V101_PATH = LABEL_DIR / "Cosmic_CancerGeneCensus_v101_GRCh38.tsv"
V104_PATH = LABEL_DIR / "Cosmic_CancerGeneCensus_v104_GRCh38.tsv"
PANCAN_PATH = LABEL_DIR / "pancan_genelist_for_train.tsv"

LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 128
EPOCHS = 80
PATIENCE = 20
REPEATS = 5
BASE_SEED = 42
VAL_POS_FRAC = 0.15
NEG_TRAIN, NEG_VAL, NEG_TEST = 0.70, 0.15, 0.15
METHODS = ("ifsot", "emogi", "hgdc")
METHOD_EPOCHS = {
    "ifsot": EPOCHS,
    "emogi": emogi_train.EPOCHS,
    "hgdc": hgdc_train.EPOCHS,
}
METHOD_PATIENCE = {
    "ifsot": PATIENCE,
    "emogi": emogi_train.PATIENCE,
    "hgdc": hgdc_train.PATIENCE,
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def bce_loss(labels: np.ndarray, device: torch.device) -> nn.BCEWithLogitsLoss:
    positive = float((labels > 0.5).sum())
    negative = float((labels <= 0.5).sum())
    if positive == 0:
        raise ValueError("training split has no positive labels")
    weight = torch.tensor(negative / positive, dtype=torch.float32, device=device)
    return nn.BCEWithLogitsLoss(pos_weight=weight)


def train_epoch(model, loader, criterion, optimizer, device, graphs) -> float:
    model.train()
    total = 0.0
    steps = 0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        optimizer.zero_grad()
        logits = model(batch, graphs)["cancer"].squeeze(-1)
        loss = criterion(logits, batch["labels"])
        loss.backward()
        optimizer.step()
        total += float(loss)
        steps += 1
    if steps == 0:
        raise ValueError("training loader is empty")
    return total / steps


@torch.no_grad()
def evaluate(model, loader, device, graphs):
    model.eval()
    scores, labels, genes = [], [], []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        logits = model(batch, graphs)["cancer"].squeeze(-1)
        scores.append(torch.sigmoid(logits).cpu())
        labels.append(batch["labels"].cpu())
        genes.append(batch["gene_indices"].cpu())
    y_score = torch.cat(scores).numpy()
    y_true = torch.cat(labels).numpy()
    gene_idx = torch.cat(genes).numpy()
    auroc, auprc = auroc_auprc(y_true, y_score)
    return auroc, auprc, gene_idx, y_true, y_score


def load_census_symbols(path: Path) -> set[str]:
    frame = pd.read_csv(path, sep="\t", usecols=["GENE_SYMBOL"])
    return set(frame["GENE_SYMBOL"].dropna().astype(str).str.strip())


def load_pancan_neg_symbols() -> set[str]:
    frame = pd.read_csv(PANCAN_PATH, sep="\t")
    neg = frame.loc[frame["Label"].astype(int) == 0, "Hugosymbol"]
    return set(neg.dropna().astype(str).str.strip())


def symbols_to_idx(symbols: set[str], g2i: dict[str, int]) -> np.ndarray:
    return np.array(
        sorted(g2i[name] for name in symbols if name in g2i), dtype=np.int64
    )


def make_loader(data, labels: torch.Tensor, indices, shuffle: bool) -> DataLoader:
    dataset = _Genes(data.sequences, data.masks, labels, indices.tolist())
    return DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=shuffle, collate_fn=_collate
    )


def load_temporal_ppr(n_nodes: int, edge_index: torch.Tensor) -> torch.Tensor:
    path = TEMPORAL_PROCESSED / "ppr_aux.pt"
    if path.is_file():
        blob = torch.load(path, map_location="cpu", weights_only=False)
        if int(blob["n_nodes"]) == n_nodes:
            return blob["edge_index"]
    print("building temporal PPR auxiliary graph...", flush=True)
    edge_aux = ppr_auxiliary(edge_index.cpu(), n_nodes)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"n_nodes": n_nodes, "edge_index": edge_aux.cpu()}, path)
    print(f"wrote {path} n_nodes={n_nodes} ppr_edges={edge_aux.size(1)}", flush=True)
    return edge_aux


def split_temporal(genes: list[str], seed: int):
    g2i = {name: i for i, name in enumerate(genes)}
    universe = set(genes)
    v101 = load_census_symbols(V101_PATH)
    v104 = load_census_symbols(V104_PATH)
    extra = v104 - v101
    pancan_neg = load_pancan_neg_symbols()

    pos_all = symbols_to_idx(v101, g2i)
    pos_test = symbols_to_idx(extra, g2i)
    neg_all = symbols_to_idx(pancan_neg - v104, g2i)

    pos_tr, pos_va = train_test_split(
        pos_all,
        test_size=VAL_POS_FRAC,
        random_state=seed,
    )
    rng = np.random.RandomState(seed)
    neg_all = rng.permutation(neg_all)
    n_neg_tr = int(round(NEG_TRAIN * len(neg_all)))
    n_neg_va = int(round(NEG_VAL * len(neg_all)))
    neg_tr = neg_all[:n_neg_tr]
    neg_va = neg_all[n_neg_tr : n_neg_tr + n_neg_va]
    neg_te = neg_all[n_neg_tr + n_neg_va :]

    train_ids = np.concatenate([pos_tr, neg_tr])
    val_ids = np.concatenate([pos_va, neg_va])
    test_ids = np.concatenate([pos_test, neg_te])

    labels = torch.zeros(len(genes), dtype=torch.float32)
    labels[torch.from_numpy(pos_all)] = 1.0
    labels[torch.from_numpy(pos_test)] = 1.0

    info = {
        "v101_in_universe": int(len(pos_all)),
        "v104_new_in_universe": int(len(pos_test)),
        "v104_new_symbols": sorted(extra & universe),
        "v104_new_missing": sorted(extra - universe),
        "neg_in_universe": int(len(neg_all)),
        "n_train": int(len(train_ids)),
        "n_train_pos": int(len(pos_tr)),
        "n_train_neg": int(len(neg_tr)),
        "n_val": int(len(val_ids)),
        "n_val_pos": int(len(pos_va)),
        "n_val_neg": int(len(neg_va)),
        "n_test": int(len(test_ids)),
        "n_test_pos": int(len(pos_test)),
        "n_test_neg": int(len(neg_te)),
        "n_universe": int(len(genes)),
    }
    return train_ids, val_ids, test_ids, labels, info, pos_all, pos_test


def gene_ranks(gene_idx, y_true, y_score, genes, pos_symbols):
    order = np.argsort(-y_score)
    rank_of = {int(gene_idx[i]): rank + 1 for rank, i in enumerate(order)}
    rows = []
    for i, gid in enumerate(gene_idx):
        name = genes[int(gid)]
        if name not in pos_symbols:
            continue
        rows.append(
            {
                "gene": name,
                "prob": float(y_score[i]),
                "rank": int(rank_of[int(gid)]),
                "n_test": int(len(gene_idx)),
            }
        )
    rows.sort(key=lambda row: row["rank"])
    return rows


def _topk_hits(ranks: np.ndarray, n_pool: int, frac: float) -> dict:
    k = max(1, int(round(frac * n_pool)))
    observed = int((ranks <= k).sum())
    expected = float(len(ranks) * k / n_pool)
    return {
        "k": k,
        "observed": observed,
        "expected": expected,
        "enrichment": float(observed / expected) if expected > 0 else float("nan"),
    }


def _topk_hits_expected(
    scores: np.ndarray, query_mask: np.ndarray, n_pool: int, frac: float
) -> dict:
    k = max(1, int(round(frac * n_pool)))
    n_query = int(np.asarray(query_mask).sum())
    observed = expected_topk_hits(scores, query_mask, k)
    expected = float(n_query * k / n_pool) if n_pool else float("nan")
    return {
        "k": k,
        "observed": float(observed),
        "expected": expected,
        "enrichment": float(observed / expected) if expected else float("nan"),
    }


def pool_rank_map(score_of: dict[int, float], pool_ids: np.ndarray) -> dict[int, int]:
    pool_ids = np.asarray(pool_ids, dtype=np.int64)
    scores = np.array([score_of[int(gid)] for gid in pool_ids], dtype=float)
    order = np.argsort(-scores, kind="mergesort")
    ranks = np.empty(len(pool_ids), dtype=np.int64)
    ranks[order] = np.arange(1, len(pool_ids) + 1)
    return {int(gid): int(rank) for gid, rank in zip(pool_ids, ranks)}


def rank_in_pool(
    score_of: dict[int, float], pool_ids: np.ndarray, query_ids: np.ndarray, genes
):
    """Use average ranks and expected recovery under random tie breaking."""
    pool_ids = np.asarray(pool_ids, dtype=np.int64)
    query_ids = np.asarray(query_ids, dtype=np.int64)
    scores = np.array([score_of[int(gid)] for gid in pool_ids], dtype=float)
    ranks = average_ranks_desc(scores)
    rank_of = {int(gid): float(rank) for gid, rank in zip(pool_ids, ranks)}
    query_mask = np.isin(pool_ids, query_ids)

    n_pool = int(len(pool_ids))
    expected = (n_pool + 1) / 2.0
    rows = []
    for gid in query_ids:
        gid = int(gid)
        rank = rank_of[gid]
        rows.append(
            {
                "gene": genes[gid],
                "prob": float(score_of[gid]),
                "rank": rank,
                "n_pool": n_pool,
                "expected_rank": expected,
                "enrichment": float(expected / rank),
                "top_percentile": float(100.0 * rank / n_pool),
            }
        )
    rows.sort(key=lambda row: row["rank"])
    query_ranks = np.array([row["rank"] for row in rows], dtype=float)
    mean_rank = float(query_ranks.mean())
    median_rank = float(np.median(query_ranks))

    y_true = np.isin(pool_ids, query_ids).astype(np.float32)
    auroc, auprc = auroc_auprc(y_true, scores)
    prevalence = float(len(query_ids) / n_pool)
    return {
        "n_pool": n_pool,
        "n_query": int(len(query_ids)),
        "prevalence": prevalence,
        "expected_rank": expected,
        "mean_rank": mean_rank,
        "median_rank": median_rank,
        "enrichment_mean": float(expected / mean_rank),
        "enrichment_median": float(expected / median_rank),
        "auroc_vs_pool": float(auroc),
        "auprc_vs_pool": float(auprc),
        "auprc_random": prevalence,
        "hits": {
            "top_0.5pct": _topk_hits_expected(scores, query_mask, n_pool, 0.005),
            "top_1pct": _topk_hits_expected(scores, query_mask, n_pool, 0.01),
            "top_5pct": _topk_hits_expected(scores, query_mask, n_pool, 0.05),
            "top_10pct": _topk_hits_expected(scores, query_mask, n_pool, 0.10),
        },
        "genes": rows,
    }


def _track(best, epoch, auroc, auprc, state):
    improved = auprc > best["auprc"] or (
        auprc == best["auprc"] and auroc > best["auroc"]
    )
    if improved:
        best.update(
            epoch=epoch,
            auroc=auroc,
            auprc=auprc,
            state={key: value.detach().cpu().clone() for key, value in state.items()},
        )
    return improved


def finalize_repeat(
    *,
    data,
    labels,
    test_ids,
    pos_all,
    pos_test,
    info,
    seed,
    out_dir,
    best,
    te_auc,
    te_auprc,
    gene_idx,
    y_true,
    y_score,
    uni_idx,
    uni_score,
    history,
):
    if best["state"] is None:
        raise RuntimeError("no validation checkpoint was stored")
    torch.save(
        {"state_dict": best["state"], "epoch": best["epoch"], "seed": seed},
        out_dir / f"model_seed{seed}.pt",
    )
    term_counts = data.masks.sum(dim=1).numpy()[gene_idx]
    macro = macro_by_term_count(y_true, y_score, term_counts)
    pred = pd.DataFrame(
        {
            "gene": [data.genes[int(i)] for i in gene_idx],
            "label": y_true.astype(int),
            "prob": y_score,
        }
    ).sort_values("prob", ascending=False)
    pred["rank"] = np.arange(1, len(pred) + 1)
    pred.to_csv(out_dir / f"test_predictions_seed{seed}.tsv", sep="\t", index=False)
    ranks = gene_ranks(
        gene_idx,
        y_true,
        y_score,
        data.genes,
        set(info["v104_new_symbols"]),
    )
    all_ids = np.arange(len(data.genes), dtype=np.int64)
    score_of = {int(gid): float(score) for gid, score in zip(uni_idx, uni_score)}
    discovery_pool = np.setdiff1d(all_ids, pos_all)
    universe_pool = rank_in_pool(score_of, all_ids, pos_test, data.genes)
    discovery = rank_in_pool(score_of, discovery_pool, pos_test, data.genes)
    v101_set = set(int(i) for i in pos_all)
    new_set = set(int(i) for i in pos_test)
    disc_map = pool_rank_map(score_of, discovery_pool)
    uni_table = pd.DataFrame(
        {
            "gene": [data.genes[int(i)] for i in uni_idx],
            "in_v101": [int(i) in v101_set for i in uni_idx],
            "in_v104_new": [int(i) in new_set for i in uni_idx],
            "prob": uni_score,
            "rank_discovery": [disc_map.get(int(i), pd.NA) for i in uni_idx],
        }
    ).sort_values("prob", ascending=False)
    uni_table["rank_universe"] = np.arange(1, len(uni_table) + 1)
    uni_table.to_csv(out_dir / f"universe_ranks_seed{seed}.tsv", sep="\t", index=False)
    metrics = {
        "seed": seed,
        "best_epoch": int(best["epoch"]),
        "best_val_auroc": float(best["auroc"]),
        "best_val_auprc": float(best["auprc"]),
        "test_auroc": float(te_auc),
        "test_auprc": float(te_auprc),
        "test_macro_auroc": float(macro["macro_auroc"]),
        "test_macro_auprc": float(macro["macro_auprc"]),
        **info,
        "v104_new_ranks": ranks,
        "universe": universe_pool,
        "discovery": discovery,
    }
    return metrics, history


def run_repeat_ifsot(data, graphs, device, seed, out_dir, epochs, patience):
    set_seed(seed)
    train_ids, val_ids, test_ids, labels, info, pos_all, pos_test = split_temporal(
        data.genes,
        seed,
    )
    y_train = labels[torch.from_numpy(train_ids)].numpy()
    train_loader = make_loader(data, labels, train_ids, shuffle=True)
    val_loader = make_loader(data, labels, val_ids, shuffle=False)
    test_loader = make_loader(data, labels, test_ids, shuffle=False)
    model = IFSoT(
        data.embeddings,
        data.sequences.size(1),
        n_omics=data.graphs.multiomics.size(1),
        n_terms=data.graphs.n_terms,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = bce_loss(y_train, device)
    best = {"epoch": 0, "auroc": -1.0, "auprc": -1.0, "state": None}
    history = []
    print(
        f"  split train={info['n_train_pos']}+{info['n_train_neg']} "
        f"val={info['n_val_pos']}+{info['n_val_neg']} "
        f"test={info['n_test_pos']}+{info['n_test_neg']} "
        f"pos_weight={criterion.pos_weight.item():.4f}",
        flush=True,
    )
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, train_loader, criterion, optimizer, device, graphs)
        auroc, auprc, _, _, _ = evaluate(model, val_loader, device, graphs)
        history.append(
            {"epoch": epoch, "loss": loss, "val_auroc": auroc, "val_auprc": auprc}
        )
        _track(best, epoch, auroc, auprc, model.state_dict())
        print(
            f"  epoch {epoch:02d} loss={loss:.4f} "
            f"val AUROC={auroc:.4f} AUPRC={auprc:.4f} "
            f"best@{best['epoch']:02d} AUPRC={best['auprc']:.4f}",
            flush=True,
        )
        if epoch - best["epoch"] >= patience:
            print(f"  early stop at epoch {epoch:02d}", flush=True)
            break
    model.load_state_dict(best["state"])
    te_auc, te_auprc, gene_idx, y_true, y_score = evaluate(
        model,
        test_loader,
        device,
        graphs,
    )
    all_ids = np.arange(len(data.genes), dtype=np.int64)
    universe_loader = make_loader(data, labels, all_ids, shuffle=False)
    _, _, uni_idx, _, uni_score = evaluate(model, universe_loader, device, graphs)
    return finalize_repeat(
        data=data,
        labels=labels,
        test_ids=test_ids,
        pos_all=pos_all,
        pos_test=pos_test,
        info=info,
        seed=seed,
        out_dir=out_dir,
        best=best,
        te_auc=te_auc,
        te_auprc=te_auprc,
        gene_idx=gene_idx,
        y_true=y_true,
        y_score=y_score,
        uni_idx=uni_idx,
        uni_score=uni_score,
        history=history,
    )


def run_repeat_emogi(data, x, edge_index, device, seed, out_dir, epochs, patience):
    set_seed(seed)
    train_ids, val_ids, test_ids, labels, info, pos_all, pos_test = split_temporal(
        data.genes,
        seed,
    )
    y = labels.to(device)
    train_idx = torch.tensor(train_ids, dtype=torch.long, device=device)
    val_idx = torch.tensor(val_ids, dtype=torch.long, device=device)
    test_idx = torch.tensor(test_ids, dtype=torch.long, device=device)
    model = EMOGI(x.size(1), hidden=EMOGI_HIDDEN, dropout=EMOGI_DROP).to(device)
    optimizer = emogi_train.make_optimizer(model)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            emogi_train.POS_WEIGHT, dtype=torch.float32, device=device
        ),
    )
    best = {"epoch": 0, "auroc": -1.0, "auprc": -1.0, "state": None}
    history = []
    print(
        f"  split train={info['n_train_pos']}+{info['n_train_neg']} "
        f"val={info['n_val_pos']}+{info['n_val_neg']} "
        f"test={info['n_test_pos']}+{info['n_test_neg']} "
        f"pos_weight={emogi_train.POS_WEIGHT:.1f}",
        flush=True,
    )
    for epoch in range(1, epochs + 1):
        loss = emogi_train.train_epoch(
            model, x, edge_index, train_idx, y, criterion, optimizer
        )
        auroc, auprc, _, _, _ = emogi_train.evaluate(model, x, edge_index, val_idx, y)
        history.append(
            {"epoch": epoch, "loss": loss, "val_auroc": auroc, "val_auprc": auprc}
        )
        improved = _track(best, epoch, auroc, auprc, model.state_dict())
        if epoch == 1 or epoch % 50 == 0 or improved:
            print(
                f"  epoch {epoch:04d} loss={loss:.4f} "
                f"val AUROC={auroc:.4f} AUPRC={auprc:.4f} "
                f"best@{best['epoch']:04d} AUPRC={best['auprc']:.4f}",
                flush=True,
            )
        if epoch - best["epoch"] >= patience:
            print(f"  early stop at epoch {epoch:04d}", flush=True)
            break
    model.load_state_dict(best["state"])
    te_auc, te_auprc, gene_idx, y_true, y_score = emogi_train.evaluate(
        model,
        x,
        edge_index,
        test_idx,
        y,
    )
    all_idx = torch.arange(len(data.genes), dtype=torch.long, device=device)
    _, _, uni_idx, _, uni_score = emogi_train.evaluate(model, x, edge_index, all_idx, y)
    return finalize_repeat(
        data=data,
        labels=labels,
        test_ids=test_ids,
        pos_all=pos_all,
        pos_test=pos_test,
        info=info,
        seed=seed,
        out_dir=out_dir,
        best=best,
        te_auc=te_auc,
        te_auprc=te_auprc,
        gene_idx=gene_idx,
        y_true=y_true,
        y_score=y_score,
        uni_idx=uni_idx,
        uni_score=uni_score,
        history=history,
    )


def run_repeat_hgdc(data, graphs, device, seed, out_dir, epochs, patience):
    set_seed(seed)
    train_ids, val_ids, test_ids, labels, info, pos_all, pos_test = split_temporal(
        data.genes,
        seed,
    )
    y = labels.to(device)
    train_idx = torch.tensor(train_ids, dtype=torch.long, device=device)
    val_idx = torch.tensor(val_ids, dtype=torch.long, device=device)
    test_idx = torch.tensor(test_ids, dtype=torch.long, device=device)
    model = HGDC(graphs.x.size(1), hidden=HGDC_HIDDEN).to(device)
    optimizer = hgdc_train.make_optimizer(model)
    criterion = nn.BCEWithLogitsLoss()
    best = {"epoch": 0, "auroc": -1.0, "auprc": -1.0, "state": None}
    history = []
    print(
        f"  split train={info['n_train_pos']}+{info['n_train_neg']} "
        f"val={info['n_val_pos']}+{info['n_val_neg']} "
        f"test={info['n_test_pos']}+{info['n_test_neg']}",
        flush=True,
    )
    for epoch in range(1, epochs + 1):
        loss = hgdc_train.train_epoch(model, graphs, train_idx, y, criterion, optimizer)
        auroc, auprc, _, _, _ = hgdc_train.evaluate(model, graphs, val_idx, y)
        history.append(
            {"epoch": epoch, "loss": loss, "val_auroc": auroc, "val_auprc": auprc}
        )
        _track(best, epoch, auroc, auprc, model.state_dict())
        print(
            f"  epoch {epoch:03d} loss={loss:.4f} "
            f"val AUROC={auroc:.4f} AUPRC={auprc:.4f} "
            f"best@{best['epoch']:03d} AUPRC={best['auprc']:.4f}",
            flush=True,
        )
        if epoch - best["epoch"] >= patience:
            print(f"  early stop at epoch {epoch:03d}", flush=True)
            break
    model.load_state_dict(best["state"])
    te_auc, te_auprc, gene_idx, y_true, y_score = hgdc_train.evaluate(
        model,
        graphs,
        test_idx,
        y,
    )
    all_idx = torch.arange(len(data.genes), dtype=torch.long, device=device)
    _, _, uni_idx, _, uni_score = hgdc_train.evaluate(model, graphs, all_idx, y)
    return finalize_repeat(
        data=data,
        labels=labels,
        test_ids=test_ids,
        pos_all=pos_all,
        pos_test=pos_test,
        info=info,
        seed=seed,
        out_dir=out_dir,
        best=best,
        te_auc=te_auc,
        te_auprc=te_auprc,
        gene_idx=gene_idx,
        y_true=y_true,
        y_score=y_score,
        uni_idx=uni_idx,
        uni_score=uni_score,
        history=history,
    )


def run_repeat(method, data, ctx, device, seed, out_dir, epochs, patience):
    if method == "ifsot":
        return run_repeat_ifsot(data, ctx, device, seed, out_dir, epochs, patience)
    if method == "emogi":
        return run_repeat_emogi(
            data, ctx["x"], ctx["edge_index"], device, seed, out_dir, epochs, patience
        )
    if method == "hgdc":
        return run_repeat_hgdc(data, ctx, device, seed, out_dir, epochs, patience)
    raise ValueError(method)


def summarize(values):
    array = np.asarray(values, dtype=float)
    if array.size == 1:
        return float(array[0]), 0.0
    return mean_std(array)


def build_method_context(method: str, data, device: torch.device):
    if method == "ifsot":
        return data.graphs.to(device)
    if method == "emogi":
        return {
            "x": data.graphs.multiomics.to(device),
            "edge_index": data.graphs.ppi_edge_index.to(device),
        }
    if method == "hgdc":
        features = StandardScaler().fit_transform(data.graphs.multiomics.numpy())
        edge_index = data.graphs.ppi_edge_index
        edge_aux = load_temporal_ppr(features.shape[0], edge_index)
        print(
            f"ppi_edges={edge_index.size(1)} ppr_edges={edge_aux.size(1)} "
            f"avg_degree={edge_index.size(1) / features.shape[0]:.1f}",
            flush=True,
        )
        return HGDCGraphs(
            x=torch.tensor(features, dtype=torch.float32),
            edge_index=edge_index,
            edge_index_aux=edge_aux,
        ).to(device)
    raise ValueError(method)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Temporal CGC v101 train / v104-new test"
    )
    parser.add_argument("--method", choices=METHODS, default="ifsot")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--seed0", type=int, default=BASE_SEED)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    epochs = METHOD_EPOCHS[args.method] if args.epochs is None else args.epochs
    patience = METHOD_PATIENCE[args.method]
    out_dir = args.out_dir or (
        ROOT / "results" / f"{args.method}_temporal_v101_v104_go2024-11-03"
    )

    device = torch.device(args.device)
    if any(out_dir.glob("summary.json")) or any(out_dir.glob("model_seed*.pt")):
        raise SystemExit(
            f"{out_dir} already has a run; pass a new --out-dir so previous results stay intact"
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    print("loading 2024-11-03 GO slice …", flush=True)
    data = load_temporal_dataset()
    ctx = build_method_context(args.method, data, device)
    print(
        f"method={args.method} genes={len(data.genes)} epochs={epochs} "
        f"patience={patience} device={device} out={out_dir}",
        flush=True,
    )

    all_metrics = []
    for repeat in range(args.repeats):
        seed = args.seed0 + repeat
        print(f"\n=== repeat {repeat + 1}/{args.repeats}  seed={seed} ===", flush=True)
        metrics, history = run_repeat(
            args.method,
            data,
            ctx,
            device,
            seed,
            out_dir,
            epochs,
            patience,
        )
        all_metrics.append(metrics)
        pd.DataFrame(history).to_csv(out_dir / f"history_seed{seed}.csv", index=False)
        print(
            f"  best_ep {metrics['best_epoch']}  "
            f"val_auprc {metrics['best_val_auprc']:.4f}  "
            f"test AUROC={metrics['test_auroc']:.4f} AUPRC={metrics['test_auprc']:.4f}  "
            f"macro {metrics['test_macro_auroc']:.4f}/{metrics['test_macro_auprc']:.4f}",
            flush=True,
        )
        disc = metrics["discovery"]
        print(
            f"  discovery pool={disc['n_pool']}  "
            f"mean rank {disc['mean_rank']:.1f} vs E={disc['expected_rank']:.1f}  "
            f"enrich {disc['enrichment_mean']:.2f}x  "
            f"AUROC={disc['auroc_vs_pool']:.3f}  "
            f"AUPRC={disc['auprc_vs_pool']:.4f} (rand {disc['auprc_random']:.4f})",
            flush=True,
        )
        print("  v104-new ranks in discovery pool (universe \\ v101):", flush=True)
        for rec in disc["genes"]:
            print(
                f"    {rec['gene']:12s}  rank {rec['rank']:5d}/{rec['n_pool']}  "
                f"enrich {rec['enrichment']:.1f}x  p={rec['prob']:.3f}",
                flush=True,
            )

    keys = [
        "test_auroc",
        "test_auprc",
        "test_macro_auroc",
        "test_macro_auprc",
        "best_val_auprc",
        "best_epoch",
    ]
    summary = {
        k: {
            "mean": summarize([m[k] for m in all_metrics])[0],
            "std": summarize([m[k] for m in all_metrics])[1],
        }
        for k in keys
    }
    summary["method"] = args.method
    summary["n_test_pos"] = all_metrics[0]["n_test_pos"]
    summary["n_test_neg"] = all_metrics[0]["n_test_neg"]
    summary["v104_new_symbols"] = all_metrics[0]["v104_new_symbols"]
    summary["v104_new_missing"] = all_metrics[0]["v104_new_missing"]
    summary["universe"] = aggregate_pool(all_metrics, "universe")
    summary["discovery"] = aggregate_pool(all_metrics, "discovery")
    summary["repeats"] = all_metrics

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== {args.method} temporal v101→v104  all genes / discovery pool ===")
    print(f"new genes in universe: {summary['v104_new_symbols']}")
    print(f"new genes missing:     {summary['v104_new_missing']}")
    for title, block in (
        ("universe", summary["universe"]),
        ("discovery (\\\\ v101)", summary["discovery"]),
    ):
        print(
            f"\n  [{title}] n_pool={block['n_pool']}  "
            f"random E[rank]={block['expected_rank']:.1f}"
        )
        print(
            f"    mean rank {block['mean_rank']['mean']:.1f} ± {block['mean_rank']['std']:.1f}  "
            f"enrich {block['enrichment_mean']['mean']:.2f}x ± {block['enrichment_mean']['std']:.2f}"
        )
        print(
            f"    median rank {block['median_rank']['mean']:.1f} ± {block['median_rank']['std']:.1f}  "
            f"enrich {block['enrichment_median']['mean']:.2f}x"
        )
        print(
            f"    AUROC vs pool {block['auroc_vs_pool']['mean']:.3f} ± {block['auroc_vs_pool']['std']:.3f}  "
            f"AUPRC {block['auprc_vs_pool']['mean']:.4f} (rand {block['auprc_random']:.4f})"
        )
        for hk, hit in block["hits"].items():
            print(
                f"    {hk:10s}  {hit['observed_mean']:.1f}/{block['n_query']} "
                f"in top {hit['k']}  expected {hit['expected']:.2f}  "
                f"enrich {hit['enrichment_mean']:.2f}x"
            )
        print("    per-gene mean rank / enrichment:")
        for gene, stats in block["genes"].items():
            print(
                f"      {gene:12s}  {stats['rank_mean']:.1f} ± {stats['rank_std']:.1f}  "
                f"{stats['enrichment_mean']:.1f}x"
            )
    print(f"\nsaved {out_dir / 'summary.json'}")


def aggregate_pool(all_metrics, key: str) -> dict:
    pools = [m[key] for m in all_metrics]
    n_query = pools[0]["n_query"]
    gene_ranks: dict[str, list[float]] = {}
    gene_enr: dict[str, list[float]] = {}
    for pool in pools:
        for rec in pool["genes"]:
            gene_ranks.setdefault(rec["gene"], []).append(rec["rank"])
            gene_enr.setdefault(rec["gene"], []).append(rec["enrichment"])
    hits = {}
    for hk, spec in pools[0]["hits"].items():
        obs = [p["hits"][hk]["observed"] for p in pools]
        enr = [p["hits"][hk]["enrichment"] for p in pools]
        hits[hk] = {
            "k": spec["k"],
            "expected": spec["expected"],
            "n_query": n_query,
            "observed_mean": float(np.mean(obs)),
            "observed_std": float(np.std(obs, ddof=1)),
            "enrichment_mean": float(np.mean(enr)),
            "enrichment_std": float(np.std(enr, ddof=1)),
        }
    out = {
        "n_pool": pools[0]["n_pool"],
        "n_query": n_query,
        "prevalence": pools[0]["prevalence"],
        "expected_rank": pools[0]["expected_rank"],
        "auprc_random": pools[0]["auprc_random"],
        "hits": hits,
        "genes": {
            gene: {
                "rank_mean": float(np.mean(gene_ranks[gene])),
                "rank_std": float(np.std(gene_ranks[gene], ddof=1)),
                "enrichment_mean": float(np.mean(gene_enr[gene])),
                "enrichment_std": float(np.std(gene_enr[gene], ddof=1)),
                "expected_rank": pools[0]["expected_rank"],
            }
            for gene, _ in sorted(gene_ranks.items(), key=lambda kv: np.mean(kv[1]))
        },
    }
    for sk in (
        "mean_rank",
        "median_rank",
        "enrichment_mean",
        "enrichment_median",
        "auroc_vs_pool",
        "auprc_vs_pool",
    ):
        mu, sd = summarize([p[sk] for p in pools])
        out[sk] = {"mean": mu, "std": sd}
    return out


if __name__ == "__main__":
    main()
