from pathlib import Path
import concurrent.futures
import subprocess
import json
import hashlib

O = Path(__file__).resolve().parent
S = O / "sources"
S.mkdir(parents=True, exist_ok=True)
urls = {
    "GPL570.annot.gz": "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL570/annot/GPL570.annot.gz",
    "GSE103322_HNSCC_all_data.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE103nnn/GSE103322/suppl/GSE103322_HNSCC_all_data.txt.gz",
    "GSE39582_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE39nnn/GSE39582/matrix/GSE39582_series_matrix.txt.gz",
    "GSE59857_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE59nnn/GSE59857/matrix/GSE59857_series_matrix.txt.gz",
    "GPL10558.annot.gz": "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL10nnn/GPL10558/annot/GPL10558.annot.gz",
    "reactome_ecm_reference_entities.json": "https://reactome.org/ContentService/data/participants/R-HSA-1474244/referenceEntities",
}
for g in [
    "HALLMARK_TGF_BETA_SIGNALING",
    "HALLMARK_APICAL_JUNCTION",
    "HALLMARK_WNT_BETA_CATENIN_SIGNALING",
]:
    urls[g + ".html"] = "https://www.gsea-msigdb.org/gsea/msigdb/human/geneset/" + g


def get(item):
    name, url = item
    p = S / name
    if not p.exists() or not p.stat().st_size:
        r = subprocess.run(
            [
                "curl",
                "--silent",
                "--show-error",
                "--fail",
                "--location",
                "--retry",
                "2",
                "--connect-timeout",
                "20",
                "--max-time",
                "900",
                "--output",
                str(p) + ".part",
                url,
            ],
            capture_output=True,
            text=True,
        )
        if r.returncode:
            return {
                "name": name,
                "url": url,
                "status": "failed",
                "error": r.stderr[-1000:],
            }
        Path(str(p) + ".part").rename(p)
    return {
        "name": name,
        "url": url,
        "status": "downloaded",
        "bytes": p.stat().st_size,
        "sha256": hashlib.file_digest(p.open("rb"), "sha256").hexdigest(),
    }


if __name__ == "__main__":
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for r in pool.map(get, urls.items()):
            results.append(r)
            print(json.dumps(r), flush=True)
    (O / "download_manifest.json").write_text(json.dumps(results, indent=2))
    if any(item["status"] == "failed" for item in results):
        raise SystemExit(
            "Incomplete expression inputs. Check download_manifest.json before running preparation."
        )
