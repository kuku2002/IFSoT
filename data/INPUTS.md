# Study inputs

The [main data guide](README.md) lists the files for training and prediction. This page covers additional inputs for the paper. All paths here are relative to the repository root. See Supplementary Tables S1 and S2 for study-specific versions and settings.

## Graph and label inputs

Run `python -m data.prepare` to create local copies of the main inputs and rebuild the human GO sequences when absent. The [time-split instructions](../experiments/README.md#time-split-evaluation) list both CGC files, the frozen ontology, GAF, and embedding file. The v104 CGC table is also required for candidate selection. Keep the original `GENE_SYMBOL` column. Obtain the releases from [COSMIC](https://cancer.sanger.ac.uk/cosmic/download/cosmic) under the terms applicable to your use. The software archive excludes COSMIC source files, generated labels and curated publication mappings. Keep local inputs under the ignored paths and avoid committing them. To inspect publication overlap, supply Supplementary Data 3 from the article.

## External cancer resources

Place the following files under `analysis/cache/`. The primary analysis counts a gene once if any of the five resources has a record. The number of records in one resource does not increase this count.

| Resource | Path under the cache directory | Input |
| --- | --- | --- |
| [NCG 7.1](https://doi.org/10.5281/zenodo.14012959) | `external_db/ncg71_cancerdrivers.txt` | Unique symbols from the cancer driver annotation table, one per line without a header |
| [OncoKB](https://www.oncokb.org/cancer-genes) | `external_db/oncokb_cancerGeneList.txt` | Tab-separated cancer gene list with Hugo Symbol, Gene Type and OncoKB Annotated |
| [TSGene 2.0](https://bioinfo.uth.edu/TSGene/) | `external_db/Human_TSGs.txt` | Human table with GeneSymbol |
| [IntOGen](https://www.intogen.org/download) | `external_db/intogen_20240920/2024-06-18_IntOGen-Drivers/Compendium_Cancer_Genes.tsv` | September 2024 distribution with SYMBOL |
| CancerMine v52 | `cancermine/cancermine_collated_v52.tsv` | Collated gene records |
| CancerMine v52 | `cancermine/cancermine_sentences_v52.tsv` | Sentence records for the sensitivity analysis |
| PubMed | `external_db/pubmed_retracted_pmids.txt` | PMIDs identified as retracted publications, one per line without a header |
| MSigDB Hallmark | `enrichment/h.all.v2024.1.Hs.symbols.gmt` | The 50 human Hallmark sets in release 2024.1.Hs |

The [sensitivity analysis](../experiments/discovery/evidence_sensitivity.py) generates the records used in Table S8. It removes insufficient-evidence OncoKB records and flagged CancerMine records, then omits CancerMine altogether in the four-resource analysis.

The enrichment analysis uses 55 candidates and the full 10,528-gene discovery pool. The KEGG results in Supplementary Data 4 report 10,633 as the effective domain size returned by g:Profiler. The Hallmark analysis uses the submitted gene symbols directly. The new query records service metadata because the effective domain and adjusted P values can change over time.

## Expression

The [download script](../experiments/discovery/expression/download_inputs.py) uses curl to retrieve GEO records GSE103322, GSE39582 and GSE59857, platforms GPL570 and GPL10558, Reactome extracellular matrix organization (R-HSA-1474244), and the MSigDB Hallmark TGF-beta signaling, apical junction, and Wnt/beta-catenin signaling membership tables. Downloaded files go under `experiments/discovery/expression/sources/`. The manifest records source URLs and checksums. Use archived versions when exact historical membership is required.

[estimate.R](../experiments/discovery/expression/estimate.R) exports the ESTIMATE 1.0.13 stromal and immune signatures. If the original export is available, place it at `experiments/discovery/expression/sources/ESTIMATE_SI_geneset.tsv` and skip the R step. Use a header, one identifier column, and the stromal and immune rows in that order. These signatures are used as covariates in the GSE39582 sensitivity analysis.

## Local files

The repository includes the five [main inputs](README.md). Obtain the remaining resources separately under their providers’ terms. Keep the downloaded files, generated arrays, checkpoints, and analysis outputs in their documented directories, which are excluded from version control.
