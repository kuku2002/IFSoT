from pathlib import Path
import csv, json, re, gc, warnings
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent
S = R / "sources"
O = R / "results"
O.mkdir(exist_ok=True)
candidates = (
    R.parents[2]
    / "results/ifsot_full_v104_pancan_e12_go2025-10-10/ifsot_candidates.tsv"
)
genes = pd.read_csv(candidates, sep="\t").sort_values("cand_rank").gene.tolist()
if not genes or len(set(genes)) != len(genes):
    raise ValueError("Expected a nonempty list of distinct candidates.")


def dump(name, x):
    if isinstance(x, pd.DataFrame):
        x.to_csv(O / (name + ".tsv"), sep="\t", index=False)
        (O / (name + ".json")).write_text(
            x.to_json(orient="records", force_ascii=False, indent=2)
        )
    else:
        (O / (name + ".json")).write_text(
            json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False)
        )


def parse(s):
    m = re.fullmatch(r"(.+) \((\d+)\)", s)
    if not m:
        raise ValueError("Unrecognized matrix gene column: " + str(s))
    return m.group(1), int(m.group(2))


manifest = json.loads((R / "source_manifest.json").read_text())
known = {x["file"]: x for x in manifest}
for f in [
    "Model.csv",
    "Gene.csv",
    "CRISPRInferredCommonEssentials.csv",
    "CRISPRGeneEffect.csv",
    "CRISPRGeneDependency.csv",
]:
    assert f in known, "Download/checksum must complete first: " + f
    assert (S / f).stat().st_size == known[f]["bytes"]
md = pd.read_csv(S / "Model.csv", low_memory=False).set_index("ModelID")
assert md.index.is_unique
gt = pd.read_csv(S / "Gene.csv", low_memory=False)
ess = (
    pd.read_csv(S / "CRISPRInferredCommonEssentials.csv")
    .iloc[:, 0]
    .dropna()
    .astype(str)
)
essential_ids = {parse(x)[1] for x in ess}
header = next(csv.reader((S / "CRISPRGeneEffect.csv").open()))
ids = {}
for c in header[1:]:
    _, en = parse(c)
    if en in ids:
        raise ValueError("Duplicate Entrez ID in effect matrix")
    ids[en] = c
mapping = []
for order, g in enumerate(genes, 1):
    gtr = gt[gt.symbol.eq(g)]
    assert len(gtr) == 1, (g, len(gtr))
    en = int(gtr.iloc[0].entrez_id)
    col = ids.get(en)
    if col:
        assert parse(col)[1] == en
    mapping.append(
        {
            "candidate_order": order,
            "gene": g,
            "entrez_id": en,
            "hgnc_id": gtr.iloc[0].hgnc_id,
            "matrix_column": col,
            "mapping_status": "Exact symbol and Entrez"
            if col and parse(col)[0] == g
            else (
                "Entrez match; different symbol"
                if col
                else "Not available in release effect matrix"
            ),
            "release_common_essential": en in essential_ids,
        }
    )
mapdf = pd.DataFrame(mapping)
dump("gene_mapping", mapdf)
all_metrics = None
cand_mats = {}
model_audit = []
for kind, filename in [
    ("effect", "CRISPRGeneEffect.csv"),
    ("probability", "CRISPRGeneDependency.csv"),
]:
    h = next(csv.reader((S / filename).open()))
    frame = pd.read_csv(
        S / filename,
        index_col=0,
        dtype={c: np.float64 for c in h[1:]},
        float_precision="round_trip",
        low_memory=False,
    )
    frame.index = frame.index.astype(str)
    assert frame.index.is_unique
    missing_meta = sorted(set(frame.index) - set(md.index))
    common = frame.index.intersection(md.index, sort=False)
    normal = (
        md.loc[common, "OncotreePrimaryDisease"]
        .fillna("")
        .str.casefold()
        .eq("non-cancerous")
    )
    kept = common[~normal.to_numpy()]
    model_audit.append(
        {
            "kind": kind,
            "release_rows": len(frame),
            "metadata_missing_ids": missing_meta,
            "normal_ids_excluded": list(common[normal.to_numpy()]),
            "cancer_models_used": len(kept),
            "gene_columns": len(frame.columns),
        }
    )
    frame = frame.loc[kept]
    arr = frame.to_numpy(copy=False)
    assert not np.isinf(arr).any()
    n = np.isfinite(arr).sum(axis=0)
    vals = {}
    if kind == "effect":
        vals["n_effect_models"] = n
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            vals["mean_gene_effect"] = np.nanmean(arr, axis=0)
            vals["median_gene_effect"] = np.nanmedian(arr, axis=0)
            vals["effect_q10"], vals["effect_q90"] = np.nanquantile(
                arr, [0.1, 0.9], axis=0
            )
            vals["minimum_gene_effect"] = np.nanmin(arr, axis=0)
        for cut, key in [(-0.5, "effect_lt_neg0_5"), (-1.0, "effect_lt_neg1_0")]:
            num = (arr < cut).sum(axis=0)
            vals["n_" + key] = num
            vals["fraction_" + key] = np.divide(
                num, n, out=np.full(len(n), np.nan), where=n > 0
            )
    else:
        assert np.nanmin(arr) >= 0 and np.nanmax(arr) <= 1
        vals["n_probability_models"] = n
        vals["probability_model_coverage"] = n / len(frame)
        for cut, key in [
            (0.5, "dependent"),
            (0.75, "pdep_ge0_75"),
            (0.9, "pdep_ge0_9"),
        ]:
            num = (arr >= cut).sum(axis=0)
            vals["n_" + key + "_models"] = num
            vals["fraction_" + key] = np.divide(
                num, n, out=np.full(len(n), np.nan), where=n > 0
            )
        # A prespecified sensitivity to repeated models from the same donor.
        mt = md.loc[kept].copy()
        mt["patient_key"] = mt.PatientID.fillna(
            pd.Series(mt.index, index=mt.index)
        ).astype(str)
        patient_models = mt.sort_index().drop_duplicates("patient_key").index
        pa = frame.loc[patient_models].to_numpy(copy=False)
        pn = np.isfinite(pa).sum(axis=0)
        pdn = (pa >= 0.5).sum(axis=0)
        vals["n_patient_representatives"] = pn
        vals["fraction_dependent_patient_unique"] = np.divide(
            pdn, pn, out=np.full(len(pn), np.nan), where=pn > 0
        )
    metric = pd.DataFrame(vals, index=frame.columns)
    metric.index.name = "matrix_column"
    all_metrics = (
        metric if all_metrics is None else all_metrics.join(metric, how="outer")
    )
    cm = pd.DataFrame(index=frame.index)
    for row in mapping:
        col = row["matrix_column"]
        cm[row["gene"]] = frame[col] if col in frame.columns else np.nan
    cand_mats[kind] = cm
    cm.to_csv(O / f"candidate_{kind}_matrix.csv.gz", compression="gzip")
    print(kind, frame.shape, "complete", flush=True)
    del arr, frame
    gc.collect()
assert all_metrics is not None
all_metrics = all_metrics.reset_index()
all_metrics.insert(1, "gene", [parse(x)[0] for x in all_metrics.matrix_column])
all_metrics.insert(2, "entrez_id", [parse(x)[1] for x in all_metrics.matrix_column])
all_metrics["release_common_essential"] = all_metrics.entrez_id.isin(essential_ids)
all_metrics.to_csv(O / "all_depmap_gene_metrics.tsv", sep="\t", index=False)
met = all_metrics.set_index("entrez_id")
rows = []
for m in mapping:
    row = dict(m)
    if m["entrez_id"] in met.index:
        row.update(
            met.loc[m["entrez_id"]]
            .drop(["gene", "matrix_column", "release_common_essential"])
            .to_dict()
        )
    else:
        for c in met.columns:
            if c not in ["gene", "matrix_column", "release_common_essential"]:
                row[c] = np.nan
    rows.append(row)
summary = pd.DataFrame(rows)
assert summary.gene.tolist() == genes
modelids = cand_mats["effect"].index.union(cand_mats["probability"].index, sort=False)
models = md.loc[modelids].copy()
models.index.name = "ModelID"
models.reset_index().to_csv(O / "cancer_models_used.tsv", sep="\t", index=False)
lineage_order = models.OncotreeLineage.dropna().value_counts().index.tolist()
lineage_rows = []
top = []
for m in mapping:
    g = m["gene"]
    p = cand_mats["probability"][g]
    e = cand_mats["effect"][g]
    for lin in lineage_order:
        mi = models.index[models.OncotreeLineage.eq(lin)]
        pv = p.reindex(mi).dropna()
        ev = e.reindex(mi).dropna()
        n = len(pv)
        lineage_rows.append(
            {
                "candidate_order": m["candidate_order"],
                "gene": g,
                "lineage": lin,
                "models_in_lineage": len(mi),
                "n_probability_models": n,
                "n_dependent_models": int((pv >= 0.5).sum()),
                "fraction_dependent": float((pv >= 0.5).mean()) if n else None,
                "n_effect_models": len(ev),
                "mean_gene_effect": float(ev.mean()) if len(ev) else None,
                "median_gene_effect": float(ev.median()) if len(ev) else None,
                "eligible_n_ge10": n >= 10,
            }
        )
    for model, effect in e.dropna().sort_values(kind="mergesort").head(5).items():
        z = models.loc[model]
        top.append(
            {
                "candidate_order": m["candidate_order"],
                "gene": g,
                "ModelID": model,
                "cell_line": z.CellLineName,
                "lineage": z.OncotreeLineage,
                "primary_disease": z.OncotreePrimaryDisease,
                "gene_effect": float(effect),
                "dependency_probability": float(p[model])
                if model in p.index and pd.notna(p[model])
                else None,
            }
        )
lineage = pd.DataFrame(lineage_rows)
dump("lineage_summary", lineage)
dump("strongest_effect_models", pd.DataFrame(top))
eligible = lineage[
    lineage.eligible_n_ge10 & (lineage.n_dependent_models > 0)
].sort_values(
    ["candidate_order", "fraction_dependent", "median_gene_effect"],
    ascending=[True, False, True],
)
best = (
    eligible.groupby("gene", sort=False)
    .first()
    .reset_index()[
        [
            "gene",
            "lineage",
            "n_probability_models",
            "fraction_dependent",
            "median_gene_effect",
        ]
    ]
    .rename(
        columns={
            "lineage": "top_exploratory_lineage",
            "fraction_dependent": "lineage_fraction_dependent",
            "n_probability_models": "lineage_n_models",
            "median_gene_effect": "lineage_median_effect",
        }
    )
)
summary = summary.merge(best, on="gene", how="left", validate="one_to_one")
summary["lineage_summary_status"] = np.select(
    [
        summary.n_probability_models.isna(),
        summary.n_dependent_models.eq(0),
        summary.top_exploratory_lineage.isna(),
    ],
    [
        "Unavailable in release",
        "No measured model above dependency threshold",
        "Dependency only outside eligible lineage groups",
    ],
    default="Positive descriptive lineage signal",
)
dump("candidate_summary", summary)
longp = (
    cand_mats["probability"]
    .rename_axis("ModelID")
    .reset_index()
    .melt(id_vars="ModelID", var_name="gene", value_name="dependency_probability")
)
longe = (
    cand_mats["effect"]
    .rename_axis("ModelID")
    .reset_index()
    .melt(id_vars="ModelID", var_name="gene", value_name="gene_effect")
)
long = longp.merge(
    longe, on=["ModelID", "gene"], how="outer", validate="one_to_one"
).merge(
    models[
        ["CellLineName", "OncotreeLineage", "OncotreePrimaryDisease", "PatientID"]
    ].reset_index(),
    on="ModelID",
    how="left",
    validate="many_to_one",
)
long.to_csv(
    O / "candidate_model_readouts.tsv.gz", sep="\t", index=False, compression="gzip"
)
dump("model_audit", model_audit)
print(
    f"Saved measurements for {summary.n_probability_models.notna().sum()} of {len(genes)} candidates."
)
