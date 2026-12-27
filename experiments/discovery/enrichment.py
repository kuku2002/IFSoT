"""Candidate enrichment using a fixed discovery background."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/ifsot_full_v104_pancan_e12_go2025-10-10"
HALLMARK_GMT = ROOT / "analysis/cache/enrichment/h.all.v2024.1.Hs.symbols.gmt"
MIN_TERM, MAX_TERM, Q_CUT = 10, 500, 0.05


def _bh(pvalues: np.ndarray) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=float)
    n = pvalues.size
    order = np.argsort(pvalues)
    ranked = pvalues[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def _ora_row(source, term_id, name, foreground, background, members) -> dict | None:
    bg = set(background)
    fg = [gene for gene in foreground if gene in bg]
    term = set(members) & bg
    k_term = len(term)
    if k_term < MIN_TERM or k_term > MAX_TERM:
        return None
    overlap = sorted(set(fg) & term)
    k = len(overlap)
    n = len(fg)
    n_bg = len(bg)
    p_raw = float(hypergeom.sf(k - 1, n_bg, k_term, n)) if k else 1.0
    expected = n * k_term / n_bg
    fold = (k / expected) if expected > 0 else float("nan")
    return {
        "source": source,
        "term_id": term_id,
        "name": name,
        "p_raw": p_raw,
        "p_adj": float("nan"),
        "adj_method": "BH",
        "k": k,
        "n": n,
        "K": k_term,
        "N": n_bg,
        "fold": fold,
        "gene_ratio": k / n if n else 0.0,
        "overlap": ",".join(overlap),
        "significant": False,
    }


def parse_gmt(path: Path) -> list[tuple[str, str, list[str]]]:
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.rstrip("\n").split("\t")
        term_id = parts[0]
        genes = [gene for gene in parts[2:] if gene]
        name = term_id.replace("HALLMARK_", "").replace("_", " ").title()
        name = name.replace("Tnfa", "TNFα").replace("Nfkb", "NF-κB")
        name = name.replace("Il6", "IL6").replace("Il2", "IL2")
        name = name.replace("Uv ", "UV ").replace("Dna ", "DNA ")
        name = name.replace("Emt", "EMT").replace("Myc ", "MYC ")
        name = name.replace("Mtorc1", "mTORC1").replace("E2f", "E2F")
        name = name.replace("G2m", "G2M").replace("Kras", "KRAS")
        name = name.replace("Pi3k Akt Mtor", "PI3K/AKT/mTOR")
        rows.append((term_id, name, genes))
    return rows


def hallmark_ora(foreground: list[str], background: list[str] | None) -> pd.DataFrame:
    gmt = parse_gmt(HALLMARK_GMT)
    if background is None:
        background = sorted({gene for _, _, genes in gmt for gene in genes})
    rows = []
    for term_id, name, genes in gmt:
        row = _ora_row("Hallmark", term_id, name, foreground, background, genes)
        if row is not None:
            rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["p_adj"] = _bh(frame["p_raw"].to_numpy())
    frame["significant"] = frame["p_adj"] <= Q_CUT
    return frame.sort_values(["p_adj", "p_raw", "name"]).reset_index(drop=True)


def gprofiler_ora(foreground: list[str], background: list[str] | None) -> pd.DataFrame:
    from gprofiler import GProfiler

    gp = GProfiler(return_dataframe=True)
    payload = {
        "organism": "hsapiens",
        "query": list(foreground),
        "sources": ["KEGG", "REAC"],
        "user_threshold": 1.0,
        "significance_threshold_method": "g_SCS",
        "no_evidences": False,
        "all_results": True,
    }
    if background is not None:
        payload["background"] = list(background)
    raw = gp.profile(**payload)
    import json
    from datetime import datetime, timezone

    audit = RESULTS / "enrichment"
    audit.mkdir(exist_ok=True)
    record = {
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "request": payload,
        "metadata": getattr(gp, "meta", None),
    }
    (audit / "gprofiler_query.json").write_text(
        json.dumps(record, indent=2, default=str)
    )
    if raw is not None:
        raw.to_csv(audit / "gprofiler_response.tsv", sep="\t", index=False)
    if raw is None or raw.empty:
        return pd.DataFrame()
    source_map = {"REAC": "Reactome", "KEGG": "KEGG"}
    rows = []
    for rec in raw.itertuples(index=False):
        source = source_map.get(str(rec.source), str(rec.source))
        k_term = int(rec.term_size)
        k = int(rec.intersection_size)
        n = int(rec.query_size)
        n_bg = int(rec.effective_domain_size)
        if k_term < MIN_TERM or k_term > MAX_TERM:
            continue
        expected = n * k_term / n_bg if n_bg else float("nan")
        fold = (k / expected) if expected and expected > 0 else float("nan")
        genes = rec.intersections
        if isinstance(genes, list):
            overlap = ",".join(sorted(str(g) for g in genes))
        else:
            overlap = "" if pd.isna(genes) else str(genes)
        rows.append(
            {
                "source": source,
                "term_id": rec.native,
                "name": rec.name,
                "p_raw": float("nan"),
                "p_adj": float(rec.p_value),
                "adj_method": "g:SCS",
                "k": k,
                "n": n,
                "K": k_term,
                "N": n_bg,
                "fold": fold,
                "gene_ratio": k / n if n else 0.0,
                "overlap": overlap,
                "significant": bool(rec.significant) and float(rec.p_value) <= Q_CUT,
            }
        )
    frame = pd.DataFrame(rows)
    return frame.sort_values(["source", "p_adj", "name"]).reset_index(drop=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--online",
        action="store_true",
        help="Query g:Profiler with candidates and background genes for KEGG",
    )
    args = parser.parse_args()
    fg = pd.read_csv(RESULTS / "ifsot_candidates.tsv", sep="\t").gene.tolist()
    bg = pd.read_csv(RESULTS / "discovery_ranks.tsv", sep="\t").gene.tolist()
    if (
        not fg
        or len(set(fg)) != len(fg)
        or len(set(bg)) != len(bg)
        or not set(fg) <= set(bg)
    ):
        raise ValueError("Expected distinct candidates in the discovery pool.")
    frames = [hallmark_ora(fg, bg)]
    if args.online:
        live = gprofiler_ora(fg, bg)
        if live.empty or not live.source.eq("KEGG").any():
            raise RuntimeError(
                "g:Profiler returned no eligible KEGG terms. Inspect the query and response before reporting enrichment."
            )
        frames.append(live.loc[live.source.eq("KEGG")])
    terms = pd.concat(frames, ignore_index=True)
    out = RESULTS / "enrichment"
    out.mkdir(exist_ok=True)
    prefix = "enrich_ora" if args.online else "hallmark"
    terms.to_csv(out / f"{prefix}_all.tsv", sep="\t", index=False)
    hits = terms.loc[(terms.k >= 3) & (terms.p_adj < Q_CUT)]
    hits.to_csv(out / f"{prefix}_significant.tsv", sep="\t", index=False)
    print(hits.groupby("source").size())
