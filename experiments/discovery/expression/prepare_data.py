"""Prepare public deposited expression matrices; no association testing here."""

from pathlib import Path
import gzip, csv, json, re
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

O = Path(__file__).resolve().parent
S = O / "sources"
P = O / "processed"
P.mkdir(exist_ok=True)


def annotation(path):
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("!platform_table_begin"):
                break
        a = pd.read_csv(f, sep="\t", dtype=str).fillna("")
    return a[a.ID.ne("!platform_table_end")]


def matrix(series):
    meta = {}
    char = []
    with gzip.open(S / (series + "_series_matrix.txt.gz"), "rt") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_"):
                row = next(csv.reader([line], delimiter="\t"))
                if row[0] == "!Sample_characteristics_ch1":
                    char.append(row[1:])
                else:
                    meta.setdefault(row[0], row[1:])
        header = f.readline()
        names = next(csv.reader([header], delimiter="\t"))
        x = pd.read_csv(
            f,
            sep="\t",
            index_col=0,
            comment="!",
            names=names,
            dtype={s: np.float32 for s in names[1:]},
        )
    m = pd.DataFrame(
        {
            "sample": meta["!Sample_geo_accession"],
            "title": meta["!Sample_title"],
            "source": meta["!Sample_source_name_ch1"],
        }
    )
    for row in char:
        key = row[0].partition(":")[0]
        m[key] = [v.partition(":")[2].strip() for v in row]
    (P / (series + "_processing_metadata.json")).write_text(
        json.dumps(meta.get("!Sample_data_processing"), indent=2)
    )
    return x, m


def bulk(series, platform):
    x, m = matrix(series)
    a = annotation(platform)
    # Retain only unambiguous, exact-symbol annotation; aliases are not substituted.
    ok = a["Gene symbol"].str.match(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    a = a.loc[ok & a.ID.isin(x.index), ["ID", "Gene symbol"]].drop_duplicates()
    assert not a.ID.duplicated().any()
    x = x.loc[a.ID]
    x.index = a["Gene symbol"].values
    g = x.groupby(level=0, sort=True).median()
    # Target probe values retained independently of aggregate for sensitivity.
    raw, _ = matrix(series)
    targets = a[a["Gene symbol"].isin(["NLGN1", "TGFB2"])]
    t = raw.loc[targets.ID].T
    t.index.name = "sample"
    t.to_csv(P / (series + "_target_probes.tsv"), sep="\t")
    a.to_csv(P / (series + "_probe_mapping.tsv"), sep="\t", index=False)
    m.to_csv(P / (series + "_samples.tsv"), sep="\t", index=False)
    np.savez_compressed(
        P / (series + "_gene_expression.npz"),
        expression=g.to_numpy(np.float32),
        genes=g.index.to_numpy(str),
        samples=g.columns.to_numpy(str),
    )
    print(
        json.dumps(
            {
                "dataset": series,
                "raw_shape": raw.shape,
                "gene_shape": g.shape,
                "range": list(
                    map(
                        float,
                        [
                            np.nanmin(raw.values),
                            np.nanmedian(raw.values),
                            np.nanmax(raw.values),
                        ],
                    )
                ),
                "target_probes": targets.to_dict("records"),
                "samples_preview": m[["title", "source"]].head(2).to_dict("records"),
            }
        ),
        flush=True,
    )


def signatures():
    sets = {}
    details = {}
    for file in S.glob("HALLMARK_*.html"):
        soup = BeautifulSoup(file.read_bytes(), "html.parser")
        tables = [
            t
            for t in soup.find_all("table")
            if t.find("th") and "Source Id" in t.get_text(" ", strip=True)[:100]
        ]
        # Last table is the explicit gene membership table, not founder sets.
        if not tables:
            tables = [
                t
                for t in soup.find_all("table")
                if t.get_text(" ", strip=True).startswith("Source Id")
            ]
        table = tables[-1]
        genes = []
        for tr in table.find_all("tr")[1:]:
            td = tr.find_all("td", recursive=False)
            if len(td) >= 3:
                genes.append(td[2].get_text(strip=True))
        assert len(genes) >= 40, (file.name, len(genes))
        sets[file.stem] = sorted(set(genes) - {"NLGN1", "TGFB2"})
        details[file.stem] = {
            "original_n": len(set(genes)),
            "after_target_removal": len(sets[file.stem]),
            "source": file.name,
        }
    entries = json.loads((S / "reactome_ecm_reference_entities.json").read_text())
    # Canonical first gene name of each UniProt reference protein; exclude chemicals.
    genes = {
        r["geneName"][0]
        for r in entries
        if r.get("databaseName") == "UniProt" and r.get("geneName")
    }
    sets["REACTOME_ECM_ORGANIZATION"] = sorted(genes - {"NLGN1", "TGFB2"})
    details["REACTOME_ECM_ORGANIZATION"] = {
        "reactome_id": "R-HSA-1474244",
        "original_n": len(genes),
        "after_target_removal": len(sets["REACTOME_ECM_ORGANIZATION"]),
        "rule": "canonical first geneName of unique UniProt reference proteins",
    }
    (P / "gene_sets.json").write_text(json.dumps(sets, indent=2))
    (P / "gene_set_manifest.json").write_text(json.dumps(details, indent=2))
    print("GENE SETS", {k: len(v) for k, v in sets.items()}, flush=True)


def singlecell():
    with gzip.open(S / "GSE103322_HNSCC_all_data.txt.gz", "rt") as f:
        cells = f.readline().rstrip("\n").split("\t")[1:]
        metarows = [f.readline().rstrip("\n").split("\t") for _ in range(5)]
        x = pd.read_csv(
            f,
            sep="\t",
            header=None,
            index_col=0,
            dtype={i: np.float32 for i in range(1, len(cells) + 1)},
        )
    x.columns = cells
    x.index = x.index.str.strip("'")
    assert not x.index.duplicated().any()
    m = pd.DataFrame({row[0]: row[1:] for row in metarows}, index=cells)
    m.index.name = "cell"
    m["patient"] = [
        re.match(r"^(?:HNSCC|HN)_?(\d+)(?:_|$)", s).group(1)
        if re.match(r"^(?:HNSCC|HN)_?(\d+)(?:_|$)", s)
        else ""
        for s in cells
    ]
    m["patient"] = m.patient.map(lambda s: "HN" + s if s else "unresolved_combo")
    m["is_malignant"] = m["classified  as cancer cell"].astype(int).eq(1)
    m["cell_type"] = np.where(m.is_malignant, "Malignant", m["non-cancer cell type"])
    m["cell_type"] = m.cell_type.str.lstrip("-").replace({"0": "Unresolved"})
    # Simplify only spelling/plural variants; retain author labels in source columns.
    m["TGFB2"] = x.loc["TGFB2"].to_numpy()
    m["n_detected"] = (x.to_numpy() > 0).sum(axis=0)
    m["sum_deposited_expression"] = x.sum(axis=0).to_numpy()
    m.to_csv(P / "GSE103322_cells.tsv", sep="\t")
    np.savez_compressed(
        P / "GSE103322_gene_expression.npz",
        expression=x.to_numpy(np.float32),
        genes=x.index.to_numpy(str),
        samples=np.array(cells),
    )
    print(
        json.dumps(
            {
                "dataset": "GSE103322",
                "shape": x.shape,
                "malignant": int(m.is_malignant.sum()),
                "patients": m.patient.value_counts().to_dict(),
                "malignant_patients": m[m.is_malignant]
                .patient.value_counts()
                .to_dict(),
                "cell_types": m.cell_type.value_counts().to_dict(),
                "TGFB2_positive": int(m.TGFB2.gt(0).sum()),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    import sys

    task = sys.argv[1] if len(sys.argv) > 1 else "all"
    if task in ["sets", "all"]:
        signatures()
    if task in ["bulk", "all"]:
        bulk("GSE59857", S / "GPL10558.annot.gz")
        bulk("GSE39582", S / "GPL570.annot.gz")
    if task in ["sc", "all"]:
        singlecell()
