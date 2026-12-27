# Reproducing the IFSoT study

Run all commands from the repository root. See the [quick start](../README.md#quick-start) for the article workbooks and pretrained discovery models.

Use `python -m experiments --help` to list stages. For example, `python -m experiments masking label-budgets modalities joint` previews the commands that call the [robustness package](robustness/__main__.py). The [experiment settings](robustness/config.py) define the shared masks, label budgets and modality ranges. Add `--execute` to run the selected stages.

The YAML files specify the main model architecture, training defaults and baseline parameters. Keep the original values when loading archived checkpoints. Historical and discovery experiments use their own training schedules.

## Explore the results

The six notebooks analyze the article workbooks or local results. Training runs separately. Start with the question you want to investigate.

| Paper | Analysis | Supplementary Methods | Tables and data |
| --- | --- | --- | --- |
| Fig. 1 | [Model](../ifsot/model.py), [graph construction](../ifsot/dataset.py), [GO sequences](../ifsot/preprocessing.py) | S1–S3 | Tables S1–S2 |
| Fig. 2, Figs. S1, S3, S4 | [Benchmark and annotation counts](../notebooks/01_annotation_abundance.ipynb) | S3–S4 | Tables S3–S4, Data 1 |
| Fig. 3, Fig. S2 | [Architecture, annotation and embedding controls](../notebooks/02_functional_knowledge.ipynb) | S5 | Table S3, Data 1 |
| Fig. 4, Fig. S2 | [Data availability and gate shifts](../notebooks/03_data_availability.ipynb) | S6 | Data 2 and paired contrasts in Data 1 |
| Fig. 5, Fig. S5 | [Time-split evaluation and publication overlap](../notebooks/04_temporal_evaluation.ipynb) | S7 | Table S5, Data 3 |
| Fig. 6a–e, Fig. S6 | [Candidate selection, enrichment and external evidence](../notebooks/05_candidate_characterization.ipynb) | S8.1–S8.3 | Tables S6–S8, Data 4 |
| Fig. 6f–i, Figs. S7–S8 | [Dependency, GO term rankings and expression associations](../notebooks/06_functional_interpretation.ipynb) | S8.4–S8.8 | Table S9, Data 5–6 |

For the published results, follow the [workbook instructions](../README.md#explore-the-paper). To analyze new experiments, set `source = "local"` in the first code cell. The following stages produce the inputs for each notebook. All training stages assume the default split schedules.

| Notebook | Stages for local analysis | Workbook inputs |
| --- | --- | --- |
| 01 | `benchmark tabular ablations` | Tables S3–S4, Data 1 |
| 02 | `benchmark ablations controls` | Table S3, Data 1 |
| 03 | `benchmark controls masking label-budgets modalities joint stress-controls` | Data 1–2 |
| 04 | `temporal` and optional publication audit using Data 3 | Table S5, Data 3 |
| 05 | `discovery evidence depmap` and optional live KEGG query | Tables S6 and S8, Data 4–5 |
| 06 | `discovery expression` | Table S9, Data 6 |

The [main model](../train.py) and baselines save validation predictions alongside their checkpoints. Notebook 01 calculates the pooled, macro and pair-weighted metrics at minimum group sizes of 5, 8, 10 and 12. Notebook 02 checks control metrics against prediction scores. Notebook 03 pairs genes and splits before summarizing changes in fusion weights. Paired comparisons average fold differences within each repeat before summarizing the ten repeat means.

## Prepare a new study run

Use Python 3.12. Download the [main embedding file](../data/embeddings/README.md) to `data/embeddings/`.

```bash
python -m pip install -r requirements.txt
python data/verify.py --embeddings main
python -m data.prepare
python -m experiments benchmark
```

The last command prints the plan. Add `--execute` to start a stage. Run the stages below in order when reproducing all analyses. The independent temporal and discovery stages can also run directly after preparing their respective inputs. Use a clean work directory for a new experiment. Some training stages resume existing folds, while others replace their own output files.

The main study builds sequences for 42,597 human gene symbols and 18,850 distinct GO terms before intersecting with STRING. This preserves annotations for the multi-omics-only analysis. The graph models use 12,582 genes and 17,756 distinct terms. The input vocabulary retains the full annotation set plus PAD and UNK. Use checkpoints with the code and vocabulary that produced them.

### Run one analysis

For example, the following command runs the GFE-only variant with GO annotation lists permuted among genes with identical annotation counts.

```bash
python train.py --variant gfe_only --go-null within_count
```

Use `python train.py --help` for model variants and controls. Use `python -m experiments controls` to inspect the commands for all eight combinations. In a full reproduction, run each training command once.

## Benchmark and GO controls

For MODIG, put the original four similarity matrices in `data/raw/modig/simmatrix/` as described in the [data guide](../data/README.md). The main IFSoT model alone can be trained with `python train.py` without downloading MODIG. HGDC requires enough memory to construct the diffusion graph. The full MODIG model can exceed 10 GB of GPU memory. To run that comparison on the CPU, preview the commands with `python -m experiments benchmark`, then run the individual commands with `--device cpu` added to the MODIG commands. The full comparison can also be launched with `python -m experiments.benchmark --train`.

```bash
python -m experiments benchmark tabular ablations --execute
python -m experiments controls --execute
```

- **Benchmark** runs IFSoT, EMOGI, HGDC, MODIG, and the PPI+GO variant of MODIG. The 1,987 labeled genes enter ten repeats of five-fold validation. Training uses only training-fold labels. Validation average precision selects the checkpoint and supplies the reported fold AUPRC.
- **Tabular** compares MLP, random forest, XGBoost, and SVM on 2,889 eligible genes with multi-omics data and GO counts. The separate count-augmentation experiment uses the main 1,987 genes. For the PPI-only reference, use the corresponding ablation.
- **Ablations** train GFE only, ME only, PPI-only ME, IFSoT w/o cross-attention, and IFSoT w/o GO propagation.
- **Within-count evaluation** compares pooled and within-count metrics on the same eligible genes. The pair-weighted analysis uses IFSoT, HGDC, and the multi-omics-only MLP. The group-size analysis varies the eligibility threshold.
- **Controls** retrain IFSoT and GFE only with within-count permutation, random-marginal sampling, shuffled embeddings, or random embeddings. Each control uses one realization with seed 2026 across the 50 folds.

Fold metrics are under `results/<experiment>/fold_metrics.tsv`. The [metrics module](../ifsot/metrics.py) computes average precision and AUROC. Summaries use sample standard deviations. Each validation prediction file records the gene, label, score, GO count and split identifiers. The tabular classifier subdirectories use model keys such as `mlp` and `rf`.

## Limited data and supervision

```bash
python -m experiments masking label-budgets modalities joint --execute
python -m experiments stress-controls --execute
```

IFSoT, HGDC, and EMOGI use the original validation folds and shared nested masks. Only genes with nonzero multi-omics inputs are eligible for additional masking. A label budget counts training labels across both classes. The validation labels remain available for model selection.

| Submitted panel | Stage | Output location |
| --- | --- | --- |
| 4a | Masking with retraining | `results/robustness/4a` |
| 4b | Masking with fixed checkpoints | `results/robustness/4b` |
| 4c | Training-label budgets | `results/robustness/4c` |
| 4d | Modality removal | `results/robustness/4d` |
| 4e | Combined restrictions | `results/robustness/4e` |
| 4f–g | Original and permuted annotations | `results/robustness_go_null/within_count/` and corresponding unperturbed runs |
| 4h–i | Paired changes in the functional gate | Per-fold `preds.npz` files in panels 4b and 4c |

Run `benchmark controls` before the restriction experiments. Notebook 03 computes the group statistics, including the change in the effect of annotation permutation relative to the unrestricted reference.

## Time-split evaluation

Supply the historical human GAF and ontology from [November 3, 2024](https://release.geneontology.org/2024-11-03/) and the CGC releases under their applicable [COSMIC access terms](https://cancer.sanger.ac.uk/cosmic). Place the matching [historical embeddings](https://doi.org/10.5281/zenodo.25402546) alongside the main embedding file.

```text
data/embeddings/go_term_embeddings_GO-2024-11-03_3072d.pickle
data/raw/go_2024-11-03/go.obo
data/raw/go_2024-11-03/goa_human.gaf
data/label/Cosmic_CancerGeneCensus_v101_GRCh38.tsv
data/label/Cosmic_CancerGeneCensus_v104_GRCh38.tsv
```

```bash
python data/verify.py --embeddings temporal
python -m data.prepare --temporal
python -m experiments temporal --execute
```

The [time-split notebook](../notebooks/04_temporal_evaluation.ipynb) computes test and pool average precision, tie-aware recovery and matched percentiles from local predictions. Five runs use seeds 42–46. Each labeled test set contains 15 eligible later additions and 189 reference negatives. The 11,942-gene pool excludes CGC v101 members. The top 1% and 5% contain 119 and 597 genes.

The optional publication audit uses the evidence worksheet from Supplementary Data 3. With the historical human GAF present it also checks the original unfiltered references for each gene. No COSMIC source tables, extracted CGC label lists or gene–publication mappings are bundled.

## Candidate selection and follow-up

The discovery experiment uses the October 2025 GO snapshot and the CGC v104 file above. It combines CGC and pan-cancer positives, excludes v104 members from the negatives, and trains ten models for 12 epochs each with seeds 42–51.

```bash
python -m experiments discovery --execute
```

The paper reports 55 selected genes. The count is calculated from the rankings and may vary with the training environment. The [selection script](discovery/selection.py) reads the ten ranks for each of 10,528 genes. A candidate must have a mean rank of 105 or better, a top-105 rank in at least eight runs, and a worst rank of 526 or better. The output directory `results/ifsot_full_v104_pancan_e12_go2025-10-10/` contains `discovery_ranks.tsv`, `ifsot_candidates.tsv`, and `candidate_go_terms.tsv`.

### External evidence and enrichment

Prepare the [external inputs](../data/INPUTS.md) before running the evidence stage. This stage performs the 10,000 uniform and 10,000 count-matched draws, the record-filter sensitivity analysis, and local Hallmark enrichment.

```bash
python -m experiments evidence --execute
```

For a new KEGG query, install `gprofiler-official` and run `python -m experiments.discovery.enrichment --online`. This sends the foreground and background gene symbols to g:Profiler and records the query, service metadata, and response. The query requests KEGG and Reactome to preserve the original request. The reported enrichment table includes KEGG and Hallmark. Live annotations can change. Supplementary Data 4 contains the reported results.

### Dependency and expression

For [DepMap 24Q4](https://doi.org/10.25452/figshare.plus.27993248.v1), the downloader checks five files against the [source manifest](discovery/depmap/source_manifest.json). The analysis maps symbols to Entrez identifiers and reports the number of measured models with dependency probability at least 0.5. PRKDC has no measurement in these matrices.

```bash
python experiments/discovery/depmap/download_inputs.py
python -m experiments depmap --execute
```

Use a separate Python environment for expression analysis. See [expression inputs](../data/INPUTS.md#expression) for the ESTIMATE signatures. The downloader retrieves the processed GEO datasets and gene sets. The analysis scripts prepare matrices, calculate program scores and the six primary tests, and bootstrap adjusted associations.

```bash
python -m pip install -r experiments/discovery/expression/requirements.txt
python experiments/discovery/expression/download_inputs.py
Rscript experiments/discovery/expression/estimate.R
python -m experiments expression --execute
```

Return to the study environment to run Notebook 06. The primary table is `experiments/discovery/expression/results/primary_six_tests.tsv`. The two adjusted correlations and their intervals are in `GSE39582_sensitivity.tsv` in the same directory. Bootstrap intervals use 5,000 resamples with seed 20261130. Benjamini–Hochberg adjustment covers the six primary expression tests together. The published perturbation evidence in Supplementary Data 6 was curated from the literature.
