#!/usr/bin/env python3
"""Supplementary Figure S6 / Table S8.

Reuses the Fig. 6d random and GO-count-matched gene draws (seeds 2026 and
2027). New evidence labels are applied to those same 10,000 sets.

Filtered records
  OncoKB: drop Gene Type INSUFFICIENT_EVIDENCE only.
  CancerMine: drop a supporting sentence when its PMID is a PubMed Retracted
  Publication, or when the gene symbol in that sentence is marked with an
  asterisk. Other sentences for the same gene still count.

Curated resources only
  NCG 7.1, OncoKB without INSUFFICIENT_EVIDENCE, TSGene 2.0, IntOGen.
  CancerMine is excluded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.discovery.external_evidence import N_BOOT, SEED, summarize_null  # noqa: E402

CACHE = ROOT / "analysis" / "cache" / "external_evidence"
SENTENCES = ROOT / "analysis" / "cache" / "cancermine" / "cancermine_sentences_v52.tsv"
RETRACTED = ROOT / "analysis" / "cache" / "external_db" / "pubmed_retracted_pmids.txt"
TABLE = (
    ROOT
    / "results"
    / "ifsot_full_v104_pancan_e12_go2025-10-10"
    / "external_evidence"
    / "discovery_pool_db_match_full.tsv"
)
OUT_DIR = ROOT / "analysis" / "figures" / "supplementary"
SUMMARY = OUT_DIR / "table_s8_external_evidence.tsv"
CANDIDATES = CACHE / "s6_candidates.tsv"


def _need(go: np.ndarray, is_cand: np.ndarray) -> dict[int, int]:
    need: dict[int, int] = {}
    for count in go[is_cand]:
        key = int(count)
        need[key] = need.get(key, 0) + 1
    return need


def _random_indices(n: int, k: int, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, k), dtype=np.int32)
    for i in range(n_boot):
        out[i] = rng.choice(n, size=k, replace=False)
    return out


def _count_indices(
    labels: np.ndarray, need: dict[int, int], n_boot: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    groups = {key: np.flatnonzero(labels == key) for key in need}
    width = int(sum(need.values()))
    out = np.empty((n_boot, width), dtype=np.int32)
    for i in range(n_boot):
        pos = 0
        for key, n_take in need.items():
            pool = groups[key]
            if n_take == pool.size:
                picked = pool
            else:
                picked = rng.choice(pool, size=n_take, replace=False)
            out[i, pos : pos + n_take] = picked
            pos += n_take
    return out


def _counts(hit: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return hit[indices].sum(axis=1).astype(np.int16)


def _cancermine(genes: pd.Series) -> tuple[pd.Series, dict]:
    """Keep a Fig. 6d CancerMine gene when any collated association still has a clean sentence."""
    retracted = {
        line.strip() for line in RETRACTED.read_text().splitlines() if line.strip()
    }
    if not retracted or not all(x.isdigit() for x in retracted):
        raise RuntimeError("Expected one retracted PMID per line")
    collated = pd.read_csv(
        ROOT / "analysis" / "cache" / "cancermine" / "cancermine_collated_v52.tsv",
        sep="\t",
        usecols=["matching_id", "gene_normalized"],
        dtype=str,
    )
    collated["gene_normalized"] = collated["gene_normalized"].fillna("").str.strip()
    collated = collated[collated["gene_normalized"] != ""]
    sentences = pd.read_csv(
        SENTENCES,
        sep="\t",
        usecols=["matching_id", "pmid", "gene_normalized", "gene_name"],
        dtype=str,
    )
    sentences = sentences[
        sentences["matching_id"].isin(set(collated["matching_id"]))
    ].copy()
    sentences["gene_name"] = sentences["gene_name"].fillna("")
    sentences["gene_normalized"] = sentences["gene_normalized"].fillna("").str.strip()
    sentences["pmid"] = (
        sentences["pmid"].fillna("").str.replace(r"\.0$", "", regex=True).str.strip()
    )
    star = sentences["gene_normalized"].str.contains(r"\*", regex=True) | sentences[
        "gene_name"
    ].str.contains(r"\*", regex=True)
    retracted_row = sentences["pmid"].isin(retracted)
    bad = star | retracted_row
    good_ids = set(sentences.loc[~bad, "matching_id"])
    unaudited = set(collated["matching_id"]) - set(sentences["matching_id"])
    collated["kept_row"] = collated["matching_id"].isin(good_ids)
    by_gene = collated.groupby("gene_normalized", sort=False)["kept_row"].agg(
        n_rows="size", n_kept="sum"
    )
    kept = set(by_gene.index[by_gene["n_kept"] > 0])
    lost = by_gene[by_gene["n_kept"] == 0]
    partial = by_gene[(by_gene["n_kept"] > 0) & (by_gene["n_kept"] < by_gene["n_rows"])]
    audit = {
        "n_collated_rows": int(len(collated)),
        "n_collated_genes": int(collated["gene_normalized"].nunique()),
        "n_sentences_for_collated": int(len(sentences)),
        "n_retracted_sentences": int(retracted_row.sum()),
        "n_asterisk_sentences": int(star.sum()),
        "n_collated_rows_without_sentences": int(len(unaudited)),
        "n_genes_kept": int(len(kept)),
        "n_genes_lost_all_rows": int(len(lost)),
        "n_genes_with_partial_row_loss": int(len(partial)),
    }
    hit = genes.map(lambda gene: int(gene in kept)).astype(np.int8)
    return hit, audit


def main() -> None:
    if not SENTENCES.is_file() or not SENTENCES.stat().st_size:
        raise RuntimeError(
            f"CancerMine sentences file is missing or incomplete: {SENTENCES}"
        )
    table = pd.read_csv(TABLE, sep="\t")
    if len(table) != 10528 or not table["ifsot_candidate"].any():
        raise RuntimeError("discovery-pool table is not the Fig. 6d cohort")
    is_cand = table["ifsot_candidate"].to_numpy(dtype=bool)
    go = table["go_count"].to_numpy(dtype=np.int32)
    need = _need(go, is_cand)
    all_hit = table["any_match"].to_numpy(dtype=np.int8)

    k = int(is_cand.sum())
    random_idx = _random_indices(len(table), k, N_BOOT, SEED)
    count_idx = _count_indices(go, need, N_BOOT, SEED + 1)
    if not np.array_equal(
        _counts(all_hit, random_idx), np.load(CACHE / "null_random.npy")
    ):
        raise RuntimeError("random draws do not reproduce Fig. 6d")
    if not np.array_equal(
        _counts(all_hit, count_idx), np.load(CACHE / "null_count_matched.npy")
    ):
        raise RuntimeError("count-matched draws do not reproduce Fig. 6d")
    print("Fig. 6d draws reproduced", flush=True)

    cm_hit, cm_audit = _cancermine(table["gene"].astype(str))
    print(json.dumps(cm_audit), flush=True)
    oncokb_ok = (
        (table["OncoKB"].to_numpy(dtype=np.int8) == 1)
        & (
            table["OncoKB_gene_type"].fillna("").to_numpy(str)
            != "INSUFFICIENT_EVIDENCE"
        )
    ).astype(np.int8)
    ncg = table["NCG"].to_numpy(dtype=np.int8)
    tsg = table["TSGene"].to_numpy(dtype=np.int8)
    into = table["IntOGen"].to_numpy(dtype=np.int8)
    curated = ((ncg == 1) | (oncokb_ok == 1) | (tsg == 1) | (into == 1)).astype(np.int8)
    filtered = ((curated == 1) | (cm_hit.to_numpy(dtype=np.int8) == 1)).astype(np.int8)

    hits = {"all": all_hit, "filtered": filtered, "curated": curated}
    labels = {
        "all": "All records",
        "filtered": "Filtered records",
        "curated": "Curated resources only",
    }
    rules = {
        "all": "Fig. 6d union of NCG 7.1, OncoKB cancerGeneList, TSGene 2.0, IntOGen and CancerMine v52 collated",
        "filtered": (
            "OncoKB Gene Type INSUFFICIENT_EVIDENCE removed. A CancerMine sentence is removed when its "
            "PMID is a PubMed Retracted Publication or its gene symbol contains an asterisk; remaining "
            "sentences for that gene still count. NCG, TSGene and IntOGen are unchanged"
        ),
        "curated": (
            "NCG 7.1, OncoKB excluding INSUFFICIENT_EVIDENCE, TSGene 2.0 and IntOGen. CancerMine excluded"
        ),
    }
    rows = []
    for key in ("all", "filtered", "curated"):
        hit = hits[key]
        observed = int(hit[is_cand].sum())
        if key == "all":
            random = np.load(CACHE / "null_random.npy")
            matched = np.load(CACHE / "null_count_matched.npy")
        else:
            random = _counts(hit, random_idx)
            matched = _counts(hit, count_idx)
            np.save(CACHE / f"null_random_s6_{key}.npy", random)
            np.save(CACHE / f"null_count_s6_{key}.npy", matched)
        random_stats = summarize_null(random, observed)
        matched_stats = summarize_null(matched, observed)
        unmatched = sorted(table.loc[is_cand & (hit == 0), "gene"].astype(str))
        rows.append(
            {
                "Evidence definition": labels[key],
                "Observed hits": observed,
                "Random mean": round(random_stats["mean"], 2),
                "Random 95% interval": f"{random_stats['q025']:.0f}–{random_stats['q975']:.0f}",
                "Random P": random_stats["p_emp"],
                "Matched mean": round(matched_stats["mean"], 2),
                "Matched 95% interval": f"{matched_stats['q025']:.0f}–{matched_stats['q975']:.0f}",
                "Matched P": matched_stats["p_emp"],
                "n_matched_pool": int(hit.sum()),
                "pool_rate": float(hit.mean()),
                "unmatched_candidates": ";".join(unmatched),
                "rule": rules[key],
            }
        )
        print(
            f"{labels[key]}: {observed}/{k} pool {int(hit.sum())} "
            f"random {random_stats['mean']:.2f} ({random_stats['q025']:.0f}-{random_stats['q975']:.0f}) "
            f"P={random_stats['p_emp']:.4g}  "
            f"matched {matched_stats['mean']:.2f} ({matched_stats['q025']:.0f}-{matched_stats['q975']:.0f}) "
            f"P={matched_stats['p_emp']:.4g}",
            flush=True,
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(SUMMARY, sep="\t", index=False)
    cand = table.loc[
        is_cand,
        [
            "gene",
            "go_count",
            "NCG",
            "OncoKB",
            "OncoKB_gene_type",
            "TSGene",
            "IntOGen",
            "CancerMine",
            "CancerMine_max_cite",
        ],
    ].copy()
    cand["CancerMine_clean"] = cm_hit.to_numpy()[is_cand]
    cand["OncoKB_kept"] = oncokb_ok[is_cand]
    cand["filtered"] = filtered[is_cand]
    cand["curated"] = curated[is_cand]
    rank = pd.read_csv(
        ROOT
        / "results"
        / "ifsot_full_v104_pancan_e12_go2025-10-10"
        / "ifsot_candidates.tsv",
        sep="\t",
    )
    cand = cand.merge(rank[["gene", "cand_rank"]], on="gene", how="left").sort_values(
        "cand_rank"
    )
    cand.to_csv(CANDIDATES, sep="\t", index=False)
    (CACHE / "s6_cancermine_audit.json").write_text(
        json.dumps(cm_audit, indent=2) + "\n"
    )
    print(f"wrote {SUMMARY}", flush=True)


if __name__ == "__main__":
    main()
