"""Fixed six-test functional association analysis. Run after prepare_data.py."""

from pathlib import Path
import os, json, importlib.metadata

O = Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"] = str(O / "mplconfig")
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import gseapy

P = O / "processed"
R = O / "results"
R.mkdir(exist_ok=True)
SETS = json.loads((P / "gene_sets.json").read_text())
SEED = 20261130
B = 5000


def load(series):
    a = np.load(P / (series + "_gene_expression.npz"))
    return pd.DataFrame(a["expression"], index=a["genes"], columns=a["samples"])


def boot_rho(x, y, seed=SEED):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    rng = np.random.default_rng(seed)
    rr = []
    for start in range(0, B, 100):
        ii = rng.integers(0, len(x), (min(100, B - start), len(x)))
        a = stats.rankdata(x[ii], axis=1)
        b = stats.rankdata(y[ii], axis=1)
        a -= a.mean(1, keepdims=True)
        b -= b.mean(1, keepdims=True)
        den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
        rr.extend(
            np.divide((a * b).sum(1), den, out=np.full(len(a), np.nan), where=den > 0)
        )
    return np.nanquantile(rr, [0.025, 0.975])


def association(x, y, **meta):
    ok = np.isfinite(x) & np.isfinite(y)
    x = np.asarray(x)[ok]
    y = np.asarray(y)[ok]
    if len(x) < 8 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return dict(
            **meta,
            n=len(x),
            rho=np.nan,
            ci_low=np.nan,
            ci_high=np.nan,
            p=np.nan,
            status="unavailable",
        )
    s = stats.spearmanr(x, y)
    lo, hi = boot_rho(x, y)
    return dict(
        **meta,
        n=len(x),
        rho=float(s.statistic),
        ci_low=lo,
        ci_high=hi,
        p=float(s.pvalue),
        status="computed",
    )


def partial_rho(x, y, cov):
    x = stats.rankdata(x)
    y = stats.rankdata(y)
    cov = np.asarray(cov, float)
    if cov.ndim == 1:
        cov = cov[:, None]
    z = np.column_stack([np.ones(len(x)), stats.rankdata(cov, axis=0)])
    a = x - z @ np.linalg.lstsq(z, x, rcond=None)[0]
    b = y - z @ np.linalg.lstsq(z, y, rcond=None)[0]
    r = float(np.corrcoef(a, b)[0, 1])
    df = len(x) - z.shape[1] - 1
    p = 2 * stats.t.sf(abs(r) * np.sqrt(df / max(1e-15, 1 - r * r)), df)
    return r, float(p)


def partial_correlations(data):
    """Rank and residualize in every sample, including bootstrap samples.

    Columns: NLGN1, apical-junction score, Wnt score, stromal, immune.
    Accepts arrays of shape (replicate, tumor, variable).
    """
    ranks = stats.rankdata(data, axis=1)
    ranks -= ranks.mean(axis=1, keepdims=True)
    target, cov = ranks[:, :, :3], ranks[:, :, 3:]
    gram = np.einsum("bni,bnj->bij", cov, cov)
    rhs = np.einsum("bni,bnj->bij", cov, target)
    beta = np.linalg.solve(gram, rhs)
    residual = target - np.einsum("bni,bij->bnj", cov, beta)
    x, y = residual[:, :, 0], residual[:, :, 1:]
    num = np.einsum("bn,bnj->bj", x, y)
    den = np.sqrt((x * x).sum(axis=1)[:, None] * (y * y).sum(axis=1))
    return num / den


def partial_intervals(data):
    """Resample tumors jointly for both programs, refitting the covariates each time."""
    rng = np.random.default_rng(SEED)
    draws = []
    for start in range(0, B, 100):
        indices = rng.integers(0, len(data), (min(100, B - start), len(data)))
        draws.append(partial_correlations(data[indices]))
    boot = np.concatenate(draws)
    if not np.isfinite(boot).all():
        raise ValueError("Non-finite partial correlation in a bootstrap sample")
    return np.quantile(boot, [0.025, 0.975], axis=0)


def estimate_sets():
    d = pd.read_csv(O / "sources/ESTIMATE_SI_geneset.tsv", sep="\t")
    # R package row order verified: StromalSignature, ImmuneSignature.
    return {
        name: sorted(set(d.iloc[i, 1:].dropna()) - {"TGFB2", "NLGN1"})
        for i, name in enumerate(
            ["ESTIMATE_STROMAL_SIGNATURE", "ESTIMATE_IMMUNE_SIGNATURE"]
        )
    }


def ssgsea(x, sets):
    x = x.drop(index=["TGFB2", "NLGN1"], errors="ignore")
    score = gseapy.ssgsea(
        data=x,
        gene_sets=sets,
        outdir=None,
        sample_norm_method="rank",
        correl_norm_type="rank",
        weight=0.25,
        min_size=10,
        max_size=2000,
        permutation_num=0,
        threads=4,
        no_plot=True,
        seed=SEED,
        verbose=False,
    )
    d = score.res2d.pivot(index="Name", columns="Term", values="ES").astype(float)
    return d.reindex(x.columns)


def bulk(series):
    print("START", series, flush=True)
    x = load(series)
    m = pd.read_csv(P / (series + "_samples.tsv"), sep="\t").set_index("sample")
    if series == "GSE59857":
        m["included"] = ~m.title.isin(["FHC", "FHS", "SNU70"])
        m["exclusion"] = np.where(
            m.title.isin(["FHC", "FHS"]),
            "non-neoplastic",
            np.where(m.title.eq("SNU70"), "identity uncertain", ""),
        )
    else:
        m["included"] = m.source.str.contains("Adenocarcinoma", case=False)
        m["exclusion"] = np.where(m.included, "", "non-tumor mucosa")
    m.to_csv(R / (series + "_sample_inclusion.tsv"), sep="\t")
    keys = ["HALLMARK_APICAL_JUNCTION", "HALLMARK_WNT_BETA_CATENIN_SIGNALING"]
    sets = {k: SETS[k] for k in keys}
    if series == "GSE39582":
        sets.update(estimate_sets())
    coverage = []
    for k, v in sets.items():
        measured = sorted(set(x.index) & set(v))
        coverage.append(
            dict(
                dataset=series,
                signature=k,
                n_signature=len(v),
                n_measured=len(measured),
                fraction_measured=len(measured) / len(v),
                measured_genes=";".join(measured),
                missing_genes=";".join(sorted(set(v) - set(x.index))),
            )
        )
    sc = ssgsea(x, sets)
    sc["NLGN1"] = x.loc["NLGN1"]
    sc["title"] = m.title
    sc["included"] = m.included
    sc.to_csv(R / (series + "_sample_scores.tsv"), sep="\t", index_label="sample")
    sc = sc[m.included]
    primary = [
        association(
            sc.NLGN1,
            sc[k],
            dataset=series,
            gene="NLGN1",
            signature=k,
            method="Spearman",
            unit="sample",
        )
        for k in keys
    ]
    sensitivities = []
    probes = pd.read_csv(P / (series + "_target_probes.tsv"), sep="\t", index_col=0)
    mapping = pd.read_csv(P / (series + "_probe_mapping.tsv"), sep="\t")
    for probe in mapping.loc[mapping["Gene symbol"].eq("NLGN1"), "ID"]:
        for k in keys:
            a = association(
                probes.loc[sc.index, probe],
                sc[k],
                dataset=series,
                gene="NLGN1",
                signature=k,
                analysis="individual_probe",
                probe=probe,
            )
            sensitivities.append(a)
    if series == "GSE59857":
        # Conservative, fixed named families: same origin or obvious derivatives.
        families = [
            ["DLD1", "HCT8", "HCT15"],
            ["HT29", "WIDR"],
            ["SW480", "SW620"],
            ["COLO201", "COLO205"],
            ["COLO320", "COLO320DM", "COLO320HSR"],
            ["KM12", "KM12C", "KM12L4", "KM12SM"],
            ["SNUC2A", "SNUC2B"],
            ["LS180", "LS174T"],
            ["COGA5", "COGA5L"],
        ]
        family = {s: " / ".join(g) for g in families for s in g}
        sc["family"] = sc.title.map(family).fillna(sc.title)
        sc[["title", "family"]].to_csv(R / "GSE59857_cell_line_families.tsv", sep="\t")
        collapsed = sc.groupby("family")[["NLGN1"] + keys].median()
        for k in keys:
            sensitivities.append(
                association(
                    collapsed.NLGN1,
                    collapsed[k],
                    dataset=series,
                    gene="NLGN1",
                    signature=k,
                    analysis="conservative_family_median",
                    probe="aggregate",
                )
            )
    else:
        cov = sc[["ESTIMATE_STROMAL_SIGNATURE", "ESTIMATE_IMMUNE_SIGNATURE"]].values
        data = np.column_stack([sc.NLGN1, sc[keys], cov])
        low, high = partial_intervals(data)
        for j, k in enumerate(keys):
            r, p = partial_rho(sc.NLGN1, sc[k], cov)
            sensitivities.append(
                dict(
                    dataset=series,
                    gene="NLGN1",
                    signature=k,
                    analysis="partial_Spearman_stromal_immune",
                    ci_low=low[j],
                    ci_high=high[j],
                    n_bootstrap=B,
                    seed=SEED,
                    probe="aggregate",
                    n=len(sc),
                    rho=r,
                    p=p,
                    status="computed",
                )
            )
        for split in ["discovery", "validation"]:
            z = sc.loc[m.loc[sc.index, "dataset"].eq(split)]
            for k in keys:
                sensitivities.append(
                    association(
                        z.NLGN1,
                        z[k],
                        dataset=series,
                        gene="NLGN1",
                        signature=k,
                        analysis="original_" + split + "_subset",
                        probe="aggregate",
                    )
                )
    pd.DataFrame(sensitivities).to_csv(
        R / (series + "_sensitivity.tsv"), sep="\t", index=False
    )
    pd.DataFrame(coverage).to_csv(R / (series + "_coverage.tsv"), sep="\t", index=False)
    print(json.dumps(primary), flush=True)
    return primary


def patient_summary(values, **meta):
    a = np.array(values, float)
    a = a[np.isfinite(a)]
    if len(a) < 3:
        return dict(
            **meta,
            n=len(a),
            rho=np.nan,
            p=np.nan,
            ci_low=np.nan,
            ci_high=np.nan,
            status="unavailable",
        )
    rng = np.random.default_rng(SEED)
    boot = np.median(a[rng.integers(0, len(a), (B, len(a)))], axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    p = stats.wilcoxon(
        a, zero_method="wilcox", alternative="two-sided", method="auto"
    ).pvalue
    return dict(
        **meta,
        n=len(a),
        rho=float(np.median(a)),
        ci_low=lo,
        ci_high=hi,
        p=float(p),
        status="computed",
    )


def singlecell():
    print("START GSE103322", flush=True)
    x = load("GSE103322")
    m = pd.read_csv(P / "GSE103322_cells.tsv", sep="\t").set_index("cell")
    keys = ["REACTOME_ECM_ORGANIZATION", "HALLMARK_TGF_BETA_SIGNALING"]
    x = x.drop(index=["TGFB2", "NLGN1"], errors="ignore")
    coverage = []
    indices = {}
    for k in keys:
        measured = sorted(set(SETS[k]) & set(x.index))
        indices[k] = x.index.get_indexer(measured)
        coverage.append(
            dict(
                dataset="GSE103322",
                signature=k,
                n_signature=len(SETS[k]),
                n_measured=len(measured),
                fraction_measured=len(measured) / len(SETS[k]),
                measured_genes=";".join(measured),
                missing_genes=";".join(sorted(set(SETS[k]) - set(x.index))),
            )
        )
        assert len(measured) >= 10
        m[k] = np.nan
    for start in range(0, x.shape[1], 128):
        a = x.iloc[:, start : start + 128].to_numpy()
        ranks = stats.rankdata(-a, axis=0, method="average")
        ranks = np.minimum(ranks, 1500)
        for k, ii in indices.items():
            n = len(ii)
            rmin = n * (n + 1) / 2
            scores = 1 - (ranks[ii].sum(axis=0) - rmin) / (n * 1500 - rmin)
            m.loc[x.columns[start : start + 128], k] = scores
    m.to_csv(R / "GSE103322_cell_scores.tsv", sep="\t")
    # Patient source summaries, not cell-level inferential tests.
    source = (
        m.groupby(["patient", "cell_type"])
        .agg(
            n_cells=("TGFB2", "size"),
            n_TGFB2_positive=("TGFB2", lambda a: int((a > 0).sum())),
            mean_TGFB2=("TGFB2", "mean"),
            median_TGFB2=("TGFB2", "median"),
        )
        .reset_index()
    )
    source["fraction_TGFB2_positive"] = source.n_TGFB2_positive / source.n_cells
    source.to_csv(R / "GSE103322_TGFB2_sources.tsv", sep="\t", index=False)
    rows = []
    for pat, z in m.loc[m.is_malignant].groupby("patient"):
        pos = int((z.TGFB2 > 0).sum())
        reason = []
        if pat == "unresolved_combo":
            reason.append("patient unresolved")
        if len(z) < 30:
            reason.append("fewer than 30 malignant cells")
        if pos < 5:
            reason.append("fewer than five TGFB2-positive cells")
        for k in keys:
            why = reason.copy()
            if np.ptp(z.TGFB2) == 0 or np.ptp(z[k]) == 0:
                why.append("constant variable")
            a = dict(
                patient=pat,
                signature=k,
                n_cells=len(z),
                n_positive=pos,
                included=not why,
                exclusion="; ".join(why),
                rho=np.nan,
                depth_adjusted_rho=np.nan,
            )
            if not why:
                a["rho"] = float(stats.spearmanr(z.TGFB2, z[k]).statistic)
                a["depth_adjusted_rho"] = partial_rho(z.TGFB2, z[k], z.n_detected)[0]
            rows.append(a)
    d = pd.DataFrame(rows)
    d.to_csv(R / "GSE103322_patient_associations.tsv", sep="\t", index=False)
    primary = []
    sensitivity = []
    for k in keys:
        z = d[d.included & d.signature.eq(k)]
        primary.append(
            patient_summary(
                z.rho,
                dataset="GSE103322",
                gene="TGFB2",
                signature=k,
                method="median within-patient Spearman; Wilcoxon across patients",
                unit="patient",
            )
        )
        sensitivity.append(
            patient_summary(
                z.depth_adjusted_rho,
                dataset="GSE103322",
                gene="TGFB2",
                signature=k,
                analysis="n_detected_adjusted",
                unit="patient",
            )
        )
        sensitivity.append(
            patient_summary(
                z.loc[z.n_positive >= 10, "rho"],
                dataset="GSE103322",
                gene="TGFB2",
                signature=k,
                analysis="at_least_ten_positive_cells",
                unit="patient",
            )
        )
        # Prespecified sampling-site QC: repeat primary-site cells only, no minimum relaxed.
        vals = []
        for pat, c in m.loc[m.is_malignant & m["Lymph node"].eq(0)].groupby("patient"):
            if (
                pat != "unresolved_combo"
                and len(c) >= 30
                and (c.TGFB2 > 0).sum() >= 5
                and np.ptp(c.TGFB2) > 0
                and np.ptp(c[k]) > 0
            ):
                vals.append(stats.spearmanr(c.TGFB2, c[k]).statistic)
        sensitivity.append(
            patient_summary(
                vals,
                dataset="GSE103322",
                gene="TGFB2",
                signature=k,
                analysis="primary_site_only",
                unit="patient",
            )
        )
    pd.DataFrame(sensitivity).to_csv(
        R / "GSE103322_sensitivity.tsv", sep="\t", index=False
    )
    pd.DataFrame(coverage).to_csv(R / "GSE103322_coverage.tsv", sep="\t", index=False)
    print(json.dumps(primary), flush=True)
    return primary


if __name__ == "__main__":
    versions = {
        pkg: importlib.metadata.version(pkg)
        for pkg in ("numpy", "pandas", "scipy", "statsmodels", "gseapy")
    }
    (R / "versions.json").write_text(json.dumps(versions, indent=2))
    results = singlecell() + bulk("GSE59857") + bulk("GSE39582")
    d = pd.DataFrame(results)
    assert len(d) == 6
    d["q_BH_six"] = multipletests(d.p.fillna(1), method="fdr_bh")[1]
    d.to_csv(R / "primary_six_tests.tsv", sep="\t", index=False)
    pd.concat(
        [pd.read_csv(f, sep="\t") for f in R.glob("*_coverage.tsv")], ignore_index=True
    ).to_csv(R / "signature_coverage.tsv", sep="\t", index=False)
    print(
        d[
            ["dataset", "signature", "n", "rho", "ci_low", "ci_high", "p", "q_BH_six"]
        ].to_string(index=False),
        flush=True,
    )
