"""Rebuild the consensus list from the ten discovery rankings (Methods S8.1)."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

RUN = "ifsot_full_v104_pancan_e12_go2025-10-10"
ROOT = Path(__file__).resolve().parents[2]


def select(table):
    cols = [f"disc_{seed}" for seed in range(42, 52)]
    ranks = table[cols]
    if (
        table.gene.nunique() != 10528
        or len(table) != 10528
        or not np.all(np.sort(ranks.to_numpy(), axis=0) == np.arange(1, 10529)[:, None])
    ):
        raise ValueError("Expected ten complete rankings of 10,528 distinct genes.")
    keep = (
        (ranks.mean(axis=1) <= 105)
        & (ranks.le(105).sum(axis=1) >= 8)
        & (ranks.max(axis=1) <= 526)
    )
    hits = table.loc[keep].sort_values("rank").copy()
    hits.insert(0, "cand_rank", np.arange(1, len(hits) + 1))
    return hits


def term_ranks(folder, genes):
    parts = [
        df.loc[df.gene.isin(genes)]
        for df in pd.read_csv(
            folder / "term_scores_all.tsv.gz", sep="\t", chunksize=40000
        )
    ]
    terms = pd.concat(parts, ignore_index=True)
    ranks = terms[[f"r{i}" for i in range(42, 52)]]
    terms["median_rank"] = ranks.median(axis=1)
    terms["mean_rank"] = ranks.mean(axis=1)
    return terms.sort_values(["gene", "median_rank", "mean_rank", "go_id"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    folder = parser.parse_args().results / RUN
    hits = select(pd.read_csv(folder / "discovery_ranks.tsv", sep="\t"))
    hits.to_csv(folder / "ifsot_candidates.tsv", sep="\t", index=False)
    terms = term_ranks(folder, hits.gene)
    terms.to_csv(folder / "candidate_go_terms.tsv", sep="\t", index=False)
    print(len(hits), "candidates")
