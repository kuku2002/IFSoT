#!/usr/bin/env python3
"""Compare external records with uniform and GO-count-matched candidate sets.

For the two sensitivity analyses reported in Table S8, see evidence_sensitivity.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CACHE = ROOT / "analysis" / "cache"
DB = CACHE / "external_db"
OUT = CACHE / "external_evidence"
RESULTS = ROOT / "results" / "ifsot_full_v104_pancan_e12_go2025-10-10"
POOL_TSV = RESULTS / "discovery_ranks.tsv"
CAND_TSV = RESULTS / "ifsot_candidates.tsv"
N_BOOT = 10_000
SEED = 2026


def load_ncg() -> tuple[set[str], dict]:
    path = DB / "ncg71_cancerdrivers.txt"
    genes = {line.strip() for line in path.read_text().splitlines() if line.strip()}
    meta = {
        "source": (
            "NCG 7.1 unique symbols from NCG_cancerdrivers_annotation_supporting_evidence.tsv "
            "(Zenodo 10.5281/zenodo.14012959; Dressler et al. 2022)"
        ),
        "file": str(path.relative_to(ROOT)),
        "n_genes": len(genes),
    }
    if not genes:
        raise ValueError("Empty NCG symbol list")
    return genes, meta


def load_oncokb() -> tuple[pd.DataFrame, dict]:
    path = DB / "oncokb_cancerGeneList.txt"
    frame = pd.read_csv(path, sep="\t")
    frame["Hugo Symbol"] = frame["Hugo Symbol"].astype(str).str.strip()
    frame["Gene Type"] = frame["Gene Type"].astype(str).str.strip().replace({"nan": ""})
    meta = {
        "source": "OncoKB cancerGeneList (public API, study snapshot 2026-12-02)",
        "file": str(path.relative_to(ROOT)),
        "n_genes": int(frame["Hugo Symbol"].nunique()),
        "gene_type_counts": frame["Gene Type"].value_counts(dropna=False).to_dict(),
        "annotated_counts": frame["OncoKB Annotated"]
        .value_counts(dropna=False)
        .to_dict(),
    }
    return frame, meta


def load_tsgene() -> tuple[set[str], dict]:
    path = DB / "Human_TSGs.txt"
    frame = pd.read_csv(path, sep="\t")
    genes = set(frame["GeneSymbol"].astype(str).str.strip())
    genes.discard("")
    meta = {
        "source": "TSGene 2.0 Human_TSGs.txt (bioinfo.uth.edu)",
        "file": str(path.relative_to(ROOT)),
        "n_genes": len(genes),
    }
    return genes, meta


def load_intogen() -> tuple[set[str], dict]:
    path = (
        DB
        / "intogen_20240920"
        / "2024-06-18_IntOGen-Drivers"
        / "Compendium_Cancer_Genes.tsv"
    )
    frame = pd.read_csv(path, sep="\t")
    genes = set(frame["SYMBOL"].astype(str).str.strip())
    genes.discard("")
    meta = {
        "source": "IntOGen Compendium_Cancer_Genes.tsv (release packaged as 2024.09.20 / 2024-06-18)",
        "file": str(path.relative_to(ROOT)),
        "n_rows": int(len(frame)),
        "n_genes": len(genes),
    }
    return genes, meta


def load_cancermine() -> tuple[pd.DataFrame, dict]:
    path = CACHE / "cancermine" / "cancermine_collated_v52.tsv"
    frame = pd.read_csv(path, sep="\t")
    frame["gene_normalized"] = frame["gene_normalized"].astype(str).str.strip()
    frame["citation_count"] = pd.to_numeric(
        frame["citation_count"], errors="coerce"
    ).fillna(0)
    grouped = (
        frame.groupby("gene_normalized", sort=False)
        .agg(
            cm_citations=("citation_count", "sum"),
            cm_max_cite=("citation_count", "max"),
            cm_n_rows=("citation_count", "size"),
        )
        .reset_index()
    )
    meta = {
        "source": "CancerMine v52 collated (Zenodo 10.5281/zenodo.23597453)",
        "file": str(path.relative_to(ROOT)),
        "n_rows": int(len(frame)),
        "n_genes": int(len(grouped)),
        "primary_rule": "any gene in cancermine_collated_v52.tsv is a hit (citation_count == 1 included)",
    }
    return grouped, meta


def go_counts() -> dict[str, int]:
    names = np.load(ROOT / "data/processed/go_gene_names.npy", allow_pickle=True)
    masks = np.load(ROOT / "data/processed/go_masks.npy")
    counts: dict[str, int] = {}
    for gene, n_term in zip(names, masks.sum(axis=1)):
        key = str(gene)
        n_int = int(n_term)
        if key not in counts or n_int > counts[key]:
            counts[key] = n_int
    return counts


def p_emp(null: np.ndarray, observed: int) -> float:
    return float((1 + int(np.sum(null >= observed))) / (null.size + 1))


def summarize_null(null: np.ndarray, observed: int) -> dict:
    return {
        "observed": int(observed),
        "n_boot": int(null.size),
        "mean": float(null.mean()),
        "std": float(null.std(ddof=1)),
        "median": float(np.median(null)),
        "q025": float(np.quantile(null, 0.025)),
        "q975": float(np.quantile(null, 0.975)),
        "n_ge_obs": int(np.sum(null >= observed)),
        "p_emp": p_emp(null, observed),
        "max": int(null.max()),
        "min": int(null.min()),
    }


def sample_random(hit: np.ndarray, k: int, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = hit.size
    out = np.empty(n_boot, dtype=np.int16)
    for i in range(n_boot):
        idx = rng.choice(n, size=k, replace=False)
        out[i] = int(hit[idx].sum())
    return out


def sample_stratified(
    hit: np.ndarray,
    labels: np.ndarray,
    need: dict[int, int],
    n_boot: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    groups = {key: np.flatnonzero(labels == key) for key in need}
    out = np.empty(n_boot, dtype=np.int16)
    for i in range(n_boot):
        total = 0
        for key, n_take in need.items():
            pool = groups[key]
            if n_take == pool.size:
                total += int(hit[pool].sum())
            else:
                pick = rng.choice(pool, size=n_take, replace=False)
                total += int(hit[pick].sum())
        out[i] = total
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    DB.mkdir(parents=True, exist_ok=True)

    pool = pd.read_csv(POOL_TSV, sep="\t")
    pool["gene"] = pool["gene"].astype(str).str.strip()
    cand = pd.read_csv(CAND_TSV, sep="\t")
    cand_genes = set(cand["gene"].astype(str).str.strip())
    if len(pool) != 10528:
        raise ValueError(f"expected 10528 discovery-pool genes, got {len(pool)}")
    if (
        not cand_genes
        or len(cand_genes) != len(cand)
        or not cand_genes.issubset(pool.gene)
    ):
        raise ValueError("Expected unique candidate genes in the discovery pool.")

    counts = go_counts()
    missing = [g for g in pool.gene if g not in counts]
    if missing:
        raise ValueError(
            f"{len(missing)} pool genes lack GO counts, e.g. {missing[:5]}"
        )

    ncg, ncg_meta = load_ncg()
    oncokb, oncokb_meta = load_oncokb()
    tsgene, tsgene_meta = load_tsgene()
    intogen, intogen_meta = load_intogen()
    cancermine, cm_meta = load_cancermine()

    oncokb_any = set(oncokb["Hugo Symbol"])
    oncokb_type = dict(zip(oncokb["Hugo Symbol"], oncokb["Gene Type"]))
    cm_map = cancermine.set_index("gene_normalized")

    rows = []
    for rec in pool.itertuples(index=False):
        gene = rec.gene
        go_n = int(counts[gene])
        is_cand = int(gene in cand_genes)
        in_ncg = int(gene in ncg)
        in_okb = int(gene in oncokb_any)
        in_tsg = int(gene in tsgene)
        in_into = int(gene in intogen)
        if gene in cm_map.index:
            cm_row = cm_map.loc[gene]
            in_cm = 1
            cm_cite = int(cm_row["cm_citations"])
            cm_max = int(cm_row["cm_max_cite"])
        else:
            in_cm = 0
            cm_cite = 0
            cm_max = 0
        any_match = int(in_ncg or in_okb or in_tsg or in_into or in_cm)
        rows.append(
            {
                "gene": gene,
                "go_count": go_n,
                "ifsot_candidate": is_cand,
                "NCG": in_ncg,
                "OncoKB": in_okb,
                "TSGene": in_tsg,
                "IntOGen": in_into,
                "CancerMine": in_cm,
                "any_match": any_match,
                "OncoKB_gene_type": oncokb_type.get(gene, ""),
                "CancerMine_citations": cm_cite,
                "CancerMine_max_cite": cm_max,
                "disc_mean": float(rec.disc_mean),
            }
        )
    table = pd.DataFrame(rows)
    table_path = OUT / "discovery_pool_db_match.tsv"
    table.to_csv(table_path, sep="\t", index=False)
    supp = RESULTS / "external_evidence"
    supp.mkdir(parents=True, exist_ok=True)
    public_cols = [
        "gene",
        "go_count",
        "ifsot_candidate",
        "NCG",
        "OncoKB",
        "TSGene",
        "IntOGen",
        "CancerMine",
        "any_match",
    ]
    table[public_cols].to_csv(
        supp / "discovery_pool_db_match.tsv", sep="\t", index=False
    )
    table.to_csv(supp / "discovery_pool_db_match_full.tsv", sep="\t", index=False)

    cand_tab = table.loc[table.ifsot_candidate == 1].copy()
    cand_tab = cand_tab.merge(
        cand[["gene", "cand_rank", "disc_mean"]].rename(
            columns={"disc_mean": "disc_mean_cand"}
        ),
        on="gene",
        how="left",
    )
    cand_tab.sort_values("cand_rank").to_csv(
        OUT / "candidates_db_match.tsv", sep="\t", index=False
    )
    cand_tab.sort_values("cand_rank").to_csv(
        supp / "candidates_db_match.tsv", sep="\t", index=False
    )

    hit = table["any_match"].to_numpy(dtype=np.int8)
    is_cand = table["ifsot_candidate"].to_numpy(dtype=bool)
    go_n = table["go_count"].to_numpy(dtype=np.int32)
    t_obs = int(hit[is_cand].sum())
    k = int(is_cand.sum())

    cand_counts = go_n[is_cand]
    need_exact = dict(Counter(int(x) for x in cand_counts))
    rng_random = sample_random(hit, k, N_BOOT, SEED)
    rng_count = sample_stratified(hit, go_n, need_exact, N_BOOT, SEED + 1)
    np.save(OUT / "null_random.npy", rng_random)
    np.save(OUT / "null_count_matched.npy", rng_count)
    db_cols = ["NCG", "OncoKB", "TSGene", "IntOGen", "CancerMine"]
    cand_db = {c: int(cand_tab[c].sum()) for c in db_cols}
    pool_db = {c: int(table[c].sum()) for c in db_cols}

    summary = {
        "n_pool": int(len(table)),
        "n_candidates": k,
        "n_boot": N_BOOT,
        "seed": SEED,
        "observed_any": t_obs,
        "pool_any_rate": float(hit.mean()),
        "cand_any_rate": float(hit[is_cand].mean()),
        "candidate_db_hits": cand_db,
        "pool_db_hits": pool_db,
        "random": summarize_null(rng_random, t_obs),
        "count_matched": summarize_null(rng_count, t_obs),
        "sources": {
            "NCG": ncg_meta,
            "OncoKB": oncokb_meta,
            "TSGene": tsgene_meta,
            "IntOGen": intogen_meta,
            "CancerMine": cm_meta,
        },
        "unmatched_candidates": sorted(
            cand_tab.loc[cand_tab.any_match == 0, "gene"].astype(str)
        ),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (supp / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(json.dumps(summary, indent=2))
    print(f"wrote {table_path}", flush=True)


if __name__ == "__main__":
    main()
