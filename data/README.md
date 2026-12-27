# Data organization

The repository provides source inputs. All IFSoT-derived arrays and graph caches are generated locally under `processed/`.

## Bundled source inputs

| Path | Content |
|---|---|
| `raw/string_SYMBOLS_highconf.tsv` | Human STRING v11.0 PPI input; score ≥0.85 |
| `raw/multiomics_features.tsv` | EMOGI-preprocessed TCGA features used as molecular source input |
| `raw/pancan_genelist_for_train.tsv` | Distributed pan-cancer reference labels |
| `raw/go.obo` | GO ontology release 2025-10-10 |
| `raw/goa_human.gaf.gz` | Main-experiment human GAF from the GO 2025-10-10 archive; 15,530,828 bytes |

The exact files used are recorded by SHA-256 in `manifest.json`. GAF source: [GO 2025-10-10 archive](https://release.geneontology.org/2025-10-10/annotations/goa_human.gaf.gz).

## Main preprocessing

Run from the repository root:

```bash
python -m data.prepare
```

The command reads `.gaf.gz` without manual decompression. It uses gene symbols in GAF column 3 and GO IDs in column 5, drops NOT annotations, resolves alternative/obsolete IDs with OBO, deduplicates annotations, and sorts GO terms by ID. There is no evidence-code/namespace filter or ancestor expansion. Genes retain STRING endpoint order.

The final universe has 12,582 genes, including 723 positive and 1,264 negative labeled genes. Molecular features have 64 dimensions, with 2,168 missing own-feature rows zero-filled. The full vocabulary contains 18,850 distinct terms plus PAD and UNK. The induced graph contains 17,756 of these terms. The larger vocabulary retains annotations for the multi-omics-only comparison. The processed arrays are generated under `data/processed/`.

## External embeddings

Place the original `go_term_embeddings_GO-2025-10-10_3072d.pickle` in `embeddings/`. It contains frozen 3,072-dimensional vectors keyed by GO ID; expected size is 1,186,874,910 bytes. Download it from [Zenodo (DOI: 10.5281/zenodo.25402546)](https://doi.org/10.5281/zenodo.25402546). The expected SHA-256 is in `manifest.json`. The loader constructs a vocabulary-aligned float32 matrix with zero PAD/UNK rows. Preprocessing does not require the embedding, while IFSoT training and prediction do. The temporal file is `go_term_embeddings_GO-2024-11-03_3072d.pickle` (489,124,012 bytes), used with the historical 2024-11-03 inputs. The dates in both filenames identify the GO knowledge release. Verify file hashes before loading pickle files.

## Optional comparison inputs

MODIG's original similarity matrices, approximately 9 GB total, are external inputs. Download `MODIG.zip` from the [original MODIG archive](https://doi.org/10.5281/zenodo.7057241), linked by [MODIG upstream](https://github.com/zjupgx/modig), and extract its `simmatrix/` folder. Default locations and thresholds:

| File | Threshold |
|---|---|
| `raw/modig/simmatrix/GOSemSim_matrix.csv` | 0.8 |
| `raw/modig/simmatrix/expsim_matrix.csv` | 0.8 |
| `raw/modig/simmatrix/seqsim_rrbs_matrix.csv` | 0.8 |
| `raw/modig/simmatrix/pathsim_matrix.csv` | 0.6 |

Despite their extensions these matrices are tab-separated.

## Attribution

The molecular features and labels originate from the EMOGI distributed inputs; the PPI is the STRING network used by the study. Ontology and annotation inputs are from the Gene Ontology release 2025-10-10. MODIG matrices originate from its upstream resources. Third-party resources retain their original attribution and usage terms.
