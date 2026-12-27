#!/usr/bin/env python3
"""Full-label IFSoT for candidate ranking and case analysis.

Positives: (CGC v104 ∪ pancan Label=1) ∩ universe.
Negatives: pancan Label=0 ∩ universe, minus any v104 conflict.
Unlabeled genes stay on the graph and never enter the loss.
Fixed 12 epochs, 10 init seeds, no validation split.
``--go temporal``: 2024-11-03 freeze. ``--go main``: 2025-10-10 main GO.
Each slice writes its own out-dir; does not overwrite the other.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ifsot.dataset import DATA_DIR, load_dataset
from ifsot.model import IFSoT
from ifsot.temporal_data import TEMPORAL_OBO, VOCAB_PATH, load_temporal_dataset
from experiments.temporal import (
    BATCH_SIZE,
    LR,
    PANCAN_PATH,
    V104_PATH,
    WEIGHT_DECAY,
    bce_loss,
    load_census_symbols,
    make_loader,
    set_seed,
    train_epoch,
)

EPOCHS = 12
N_SEEDS = 10
BASE_SEED = 42
GO_SLICES = {
    "temporal": {
        "release": "2024-11-03",
        "out": ROOT / "results" / "ifsot_full_v104_pancan_e12_go2024-11-03",
        "obo": TEMPORAL_OBO,
        "vocab": VOCAB_PATH,
        "loader": load_temporal_dataset,
    },
    "main": {
        "release": "2025-10-10",
        "out": ROOT / "results" / "ifsot_full_v104_pancan_e12_go2025-10-10",
        "obo": DATA_DIR / "raw" / "go.obo",
        "vocab": DATA_DIR / "processed" / "go_vocab.json",
        "loader": load_dataset,
    },
}
NS = {
    "biological_process": "BP",
    "molecular_function": "MF",
    "cellular_component": "CC",
}


def parse_obo_meta(path: Path) -> dict[str, tuple[str, str]]:
    meta: dict[str, tuple[str, str]] = {}
    term_id = name = namespace = None
    in_term = False

    def commit() -> None:
        if term_id and term_id.startswith("GO:"):
            meta[term_id] = (name or "", namespace or "")

    with path.open() as handle:
        for raw in handle:
            line = raw.strip()
            if line == "[Term]":
                commit()
                in_term = True
                term_id = name = namespace = None
                continue
            if line.startswith("[") and line.endswith("]"):
                commit()
                in_term = False
                continue
            if not in_term:
                continue
            if line.startswith("id:"):
                term_id = line.split()[1]
            elif line.startswith("name:"):
                name = line.split(":", 1)[1].strip()
            elif line.startswith("namespace:"):
                namespace = line.split(":", 1)[1].strip()
        commit()
    return meta


def load_pancan() -> tuple[set[str], set[str]]:
    frame = pd.read_csv(PANCAN_PATH, sep="\t")
    symbols = frame["Hugosymbol"].dropna().astype(str).str.strip()
    labels = frame["Label"].astype(int)
    pos = set(symbols[labels == 1])
    neg = set(symbols[labels == 0])
    return pos, neg


def build_labels(genes: list[str]) -> tuple[torch.Tensor, dict]:
    g2i = {name: i for i, name in enumerate(genes)}
    universe = set(genes)
    v104 = load_census_symbols(V104_PATH)
    pancan_pos, pancan_neg = load_pancan()
    pos_sym = (v104 | pancan_pos) & universe
    conflict = pancan_neg & v104
    neg_sym = (pancan_neg - v104) & universe
    unlabeled = universe - pos_sym - neg_sym
    labels = torch.zeros(len(genes), dtype=torch.float32)
    mask = torch.zeros(len(genes), dtype=torch.float32)
    for name in pos_sym:
        i = g2i[name]
        labels[i] = 1.0
        mask[i] = 1.0
    for name in neg_sym:
        mask[g2i[name]] = 1.0
    train_ids = np.array(
        sorted(i for i, flag in enumerate(mask.tolist()) if flag > 0.5),
        dtype=np.int64,
    )
    pool_ids = np.array(
        sorted(g2i[name] for name in unlabeled),
        dtype=np.int64,
    )
    info = {
        "n_universe": len(genes),
        "n_v104_symbols": len(v104),
        "n_v104_in_universe": len(v104 & universe),
        "n_v104_missing": sorted(v104 - universe),
        "n_pancan_pos_in_universe": len(pancan_pos & universe),
        "n_pancan_neg_in_universe": len(pancan_neg & universe),
        "n_pos": len(pos_sym),
        "n_pos_v104_only": len((v104 - pancan_pos) & universe),
        "n_pos_pancan_only": len((pancan_pos - v104) & universe),
        "n_pos_both": len((v104 & pancan_pos) & universe),
        "n_neg": len(neg_sym),
        "n_neg_conflict_dropped": len(conflict & universe),
        "neg_conflict_symbols": sorted(conflict & universe),
        "n_unlabeled": len(unlabeled),
        "n_train": int(len(train_ids)),
        "n_pool": int(len(pool_ids)),
        "epochs": EPOCHS,
        "n_seeds": N_SEEDS,
        "base_seed": BASE_SEED,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "go_release": None,
        "pos_definition": "CGC v104 ∪ pancan Label=1",
        "neg_definition": "pancan Label=0 minus v104",
        "pool_definition": "universe minus labeled pos/neg",
    }
    return labels, train_ids, pool_ids, pos_sym, neg_sym, info


def pool_ranks(probs: np.ndarray, pool_ids: np.ndarray) -> np.ndarray:
    ranks = np.full(len(probs), np.nan)
    scores = probs[pool_ids]
    order = np.argsort(-scores, kind="mergesort")
    placed = np.empty(len(pool_ids), dtype=np.int64)
    placed[order] = np.arange(1, len(pool_ids) + 1)
    ranks[pool_ids] = placed
    return ranks


@torch.no_grad()
def score_all(model, data, labels, graphs, device, id2term):
    model.eval()
    n = len(data.genes)
    all_ids = np.arange(n, dtype=np.int64)
    loader = make_loader(data, labels, all_ids, shuffle=False)
    probs = np.zeros(n, dtype=np.float64)
    alphas = np.zeros(n, dtype=np.float64)
    term_rows: list[tuple[str, str, float, int]] = []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        out = model(batch, graphs)
        p = torch.sigmoid(out["cancer"].squeeze(-1)).cpu().numpy()
        a = out["alpha"].reshape(p.shape[0], -1)[:, 0].cpu().numpy()
        ts = out["term_scores"].cpu().numpy()
        seq = batch["sequences"].cpu().numpy()
        mask = batch["masks"].cpu().numpy().astype(bool)
        gidx = batch["gene_indices"].cpu().numpy()
        for i, gid in enumerate(gidx):
            gid = int(gid)
            probs[gid] = float(p[i])
            alphas[gid] = float(a[i])
            keep = mask[i]
            tokens = seq[i, keep]
            scores = ts[i, keep]
            order = np.argsort(-scores, kind="mergesort")
            ranks = np.empty(len(scores), dtype=np.int32)
            ranks[order] = np.arange(1, len(scores) + 1)
            gene = data.genes[gid]
            for tok, score, rank in zip(tokens, scores, ranks):
                term_rows.append((gene, id2term[int(tok)], float(score), int(rank)))
    return probs, alphas, term_rows


def write_term_seed(
    path: Path, rows: list[tuple[str, str, float, int]], seed: int
) -> None:
    with gzip.open(path, "wt") as handle:
        handle.write("gene\tseed\tgo_id\tscore\trank\n")
        for gene, go_id, score, rank in rows:
            handle.write(f"{gene}\t{seed}\t{go_id}\t{score:.8g}\t{rank}\n")


def run_seed(
    data,
    graphs,
    labels,
    train_ids,
    pool_ids,
    pos_sym,
    neg_sym,
    id2term,
    device,
    seed,
    out_dir,
    epochs: int,
):
    set_seed(seed)
    y_train = labels[torch.from_numpy(train_ids)].numpy()
    train_loader = make_loader(data, labels, train_ids, shuffle=True)
    model = IFSoT(
        data.embeddings,
        data.sequences.size(1),
        n_omics=data.graphs.multiomics.size(1),
        n_terms=data.graphs.n_terms,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = bce_loss(y_train, device)
    history = []
    print(
        f"seed {seed} train={int((y_train > 0.5).sum())}+{int((y_train <= 0.5).sum())} "
        f"pos_weight={criterion.pos_weight.item():.4f}",
        flush=True,
    )
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, train_loader, criterion, optimizer, device, graphs)
        history.append({"epoch": epoch, "loss": loss})
        print(f"  epoch {epoch:02d} loss={loss:.4f}", flush=True)
    state = {
        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
    }
    torch.save(
        {"state_dict": state, "epoch": epochs, "seed": seed},
        out_dir / f"model_seed{seed}.pt",
    )
    pd.DataFrame(history).to_csv(out_dir / f"history_seed{seed}.csv", index=False)
    probs, alphas, term_rows = score_all(model, data, labels, graphs, device, id2term)
    disc = pool_ranks(probs, pool_ids)
    uni_order = np.argsort(-probs, kind="mergesort")
    uni_rank = np.empty(len(probs), dtype=np.int64)
    uni_rank[uni_order] = np.arange(1, len(probs) + 1)
    frame = pd.DataFrame(
        {
            "gene": data.genes,
            "role": [
                "pos" if name in pos_sym else "neg" if name in neg_sym else "unlabeled"
                for name in data.genes
            ],
            "in_pos": [name in pos_sym for name in data.genes],
            "in_neg": [name in neg_sym for name in data.genes],
            "prob": probs,
            "alpha": alphas,
            "rank_discovery": disc,
            "rank_universe": uni_rank,
        }
    )
    frame.sort_values("prob", ascending=False, kind="mergesort").to_csv(
        out_dir / f"universe_ranks_seed{seed}.tsv",
        sep="\t",
        index=False,
        float_format="%.8g",
    )
    write_term_seed(out_dir / f"term_scores_seed{seed}.tsv.gz", term_rows, seed)
    print(
        f"  wrote seed{seed} n_terms={len(term_rows)} "
        f"pool_top={data.genes[int(np.nanargmin(disc))]}",
        flush=True,
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return probs, alphas, disc


def aggregate_ranks(
    out_dir: Path,
    genes: list[str],
    seeds: list[int],
    pool_ids: np.ndarray,
    pos_sym,
    neg_sym,
) -> pd.DataFrame:
    probs = {}
    discs = {}
    alphas = {}
    for seed in seeds:
        frame = pd.read_csv(out_dir / f"universe_ranks_seed{seed}.tsv", sep="\t")
        frame = frame.set_index(frame["gene"].astype(str)).loc[[str(g) for g in genes]]
        probs[seed] = frame["prob"].to_numpy(dtype=float)
        discs[seed] = frame["rank_discovery"].to_numpy(dtype=float)
        alphas[seed] = frame["alpha"].to_numpy(dtype=float)
    n_pool = int(len(pool_ids))
    k1 = max(1, int(round(0.01 * n_pool)))
    k5 = max(1, int(round(0.05 * n_pool)))
    disc_mat = np.column_stack([discs[s] for s in seeds])
    prob_mat = np.column_stack([probs[s] for s in seeds])
    alpha_mat = np.column_stack([alphas[s] for s in seeds])
    keep = ~np.isnan(disc_mat[:, 0])
    rows = []
    for i, gene in enumerate(genes):
        if not keep[i]:
            continue
        d = disc_mat[i]
        rows.append(
            {
                "gene": gene,
                "disc_mean": float(np.mean(d)),
                "disc_std": float(np.std(d, ddof=1)),
                "disc_median": float(np.median(d)),
                "disc_best": float(np.min(d)),
                "disc_worst": float(np.max(d)),
                "n_top1": int((d <= k1).sum()),
                "n_top5": int((d <= k5).sum()),
                "prob_mean": float(np.mean(prob_mat[i])),
                "alpha_mean": float(np.mean(alpha_mat[i])),
                **{f"disc_{s}": float(d[j]) for j, s in enumerate(seeds)},
                **{f"prob_{s}": float(prob_mat[i, j]) for j, s in enumerate(seeds)},
            }
        )
    agg = (
        pd.DataFrame(rows)
        .sort_values(["disc_mean", "disc_median", "gene"], kind="mergesort")
        .reset_index(drop=True)
    )
    agg.insert(0, "rank", np.arange(1, len(agg) + 1))
    agg["percentile"] = 100.0 * agg["disc_mean"] / n_pool
    path = out_dir / "discovery_ranks.tsv"
    agg.to_csv(path, sep="\t", index=False, float_format="%.8g")
    print(f"wrote {path} n={len(agg)} k1={k1} k5={k5}", flush=True)
    return agg


def aggregate_terms(
    out_dir: Path, seeds: list[int], obo: dict[str, tuple[str, str]]
) -> None:
    pieces = []
    for seed in seeds:
        piece = pd.read_csv(out_dir / f"term_scores_seed{seed}.tsv.gz", sep="\t")
        piece = piece.rename(columns={"score": f"s{seed}", "rank": f"r{seed}"})
        pieces.append(piece[["gene", "go_id", f"s{seed}", f"r{seed}"]])
    merged = pieces[0]
    for piece in pieces[1:]:
        merged = merged.merge(piece, on=["gene", "go_id"], how="outer")
    rank_cols = [f"r{s}" for s in seeds]
    score_cols = [f"s{s}" for s in seeds]
    ranks = merged[rank_cols].to_numpy(dtype=float)
    merged["n_terms"] = merged.groupby("gene")["go_id"].transform("size")
    merged["median_rank"] = np.nanmedian(ranks, axis=1)
    merged["mean_rank"] = np.nanmean(ranks, axis=1)
    merged["best_rank"] = np.nanmin(ranks, axis=1)
    merged["worst_rank"] = np.nanmax(ranks, axis=1)
    k20 = np.ceil(0.20 * merged["n_terms"].to_numpy(dtype=float))
    merged["n_top20"] = np.sum(ranks <= k20[:, None], axis=1).astype(int)
    merged["name"] = [obo.get(g, ("", ""))[0] for g in merged["go_id"].astype(str)]
    merged["ns"] = [
        NS.get(obo.get(g, ("", ""))[1], obo.get(g, ("", ""))[1])
        for g in merged["go_id"].astype(str)
    ]
    front = [
        "gene",
        "go_id",
        "name",
        "ns",
        "n_terms",
        "median_rank",
        "mean_rank",
        "best_rank",
        "worst_rank",
        "n_top20",
    ]
    merged = merged[front + rank_cols + score_cols]
    merged = merged.sort_values(
        ["gene", "median_rank", "mean_rank", "go_id"], kind="mergesort"
    )
    path = out_dir / "term_scores_all.tsv.gz"
    merged.to_csv(path, sep="\t", index=False, float_format="%.8g", compression="gzip")
    print(f"wrote {path} n={len(merged)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--go", choices=sorted(GO_SLICES), default="main")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS)
    parser.add_argument("--device", type=str, default="")
    args = parser.parse_args()
    slice_cfg = GO_SLICES[args.go]
    epochs = int(args.epochs)
    n_seeds = int(args.n_seeds)
    seeds = list(range(BASE_SEED, BASE_SEED + n_seeds))
    out_dir = args.out_dir if args.out_dir is not None else slice_cfg["out"]
    other_dirs = [
        cfg["out"].resolve() for key, cfg in GO_SLICES.items() if key != args.go
    ]
    if out_dir.resolve() in other_dirs:
        raise SystemExit(f"refusing to write --go {args.go} into {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"device={device} go={args.go} release={slice_cfg['release']} "
        f"out={out_dir} epochs={epochs} seeds={seeds}",
        flush=True,
    )
    data = slice_cfg["loader"]()
    graphs = data.graphs.to(device)
    labels, train_ids, pool_ids, pos_sym, neg_sym, info = build_labels(data.genes)
    info["seeds"] = seeds
    info["epochs"] = epochs
    info["n_seeds"] = n_seeds
    info["go_slice"] = args.go
    info["go_release"] = slice_cfg["release"]
    (out_dir / "label_summary.json").write_text(json.dumps(info, indent=2) + "\n")
    role = []
    for name in data.genes:
        if name in pos_sym:
            role.append("pos")
        elif name in neg_sym:
            role.append("neg")
        else:
            role.append("unlabeled")
    pd.DataFrame({"gene": data.genes, "role": role}).to_csv(
        out_dir / "gene_roles.tsv", sep="\t", index=False
    )
    vocab = json.loads(Path(slice_cfg["vocab"]).read_text())
    id2term = {int(i): t for t, i in vocab.items()}
    print(
        f"universe={info['n_universe']} pos={info['n_pos']} neg={info['n_neg']} "
        f"pool={info['n_pool']} train={info['n_train']}",
        flush=True,
    )
    for seed in seeds:
        run_seed(
            data,
            graphs,
            labels,
            train_ids,
            pool_ids,
            pos_sym,
            neg_sym,
            id2term,
            device,
            seed,
            out_dir,
            epochs,
        )
    agg = aggregate_ranks(out_dir, list(data.genes), seeds, pool_ids, pos_sym, neg_sym)
    obo = parse_obo_meta(Path(slice_cfg["obo"]))
    aggregate_terms(out_dir, seeds, obo)
    summary = {
        **info,
        "top10": agg.head(10)[
            ["rank", "gene", "disc_mean", "disc_worst", "n_top1"]
        ].to_dict("records"),
        "out_dir": str(out_dir),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
