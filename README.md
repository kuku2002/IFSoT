# IFSoT

**Harnessing gene functional knowledge to enhance multi-omics-based cancer gene prioritization**

IFSoT integrates Gene Ontology (GO) annotations with multi-omics data to prioritize candidate cancer genes. For each gene, it ranks annotated GO terms to suggest biological functions for further investigation.

[Quick start](#quick-start) · [Prediction](#prediction) · [Experiments and figures](experiments/README.md) · [Input data](data/README.md)

![The two encoders, cross-attention and gene-specific fusion in IFSoT](assets/overview.png)

## Repository guide

| Task | Where to start |
| --- | --- |
| Prepare the graph and annotations | [Data preparation](data/prepare.py) and [input guide](data/README.md) |
| Inspect the model | [Encoders](ifsot/encoders.py), [fusion and prediction](ifsot/model.py), [training](ifsot/training.py) |
| Inspect default settings | [IFSoT](configs/ifsot.yaml) and [baselines](configs/baselines.yaml) |
| Compare methods | [Benchmark](experiments/benchmark.py), [EMOGI](baselines/emogi.py), [HGDC](baselines/hgdc.py), [MODIG](baselines/modig.py), [tabular models](baselines/tabular.py) |
| Test functional knowledge | [Ablations](experiments/ablation.py) and [GO controls](experiments/go_controls.py) |
| Test incomplete data and limited supervision | [Robustness experiments](experiments/robustness/__main__.py) |
| Study emerging cancer genes | [Time split](experiments/temporal.py) and [candidate discovery](experiments/discovery/README.md) |

## Quick start

Use Python 3.12 and run commands from the repository root. Choose one of three starting points.

| Goal | Inputs | First step |
| --- | --- | --- |
| Explore the paper | Supplementary Tables and Supplementary Data 1–6 | [Open the notebooks](#explore-the-paper) |
| Score genes | Main GO embeddings and ten discovery checkpoints | [Run prediction](#prediction) |
| Train IFSoT | Main GO embeddings | [Train and evaluate](#training-and-evaluation) |

### Explore the paper

Save the article's seven Excel workbooks in `data/supplementary/` with the names `Supplementary_Tables.xlsx` and `Supplementary_Data_1.xlsx` through `Supplementary_Data_6.xlsx`. These files are distributed with the article. The default notebook workflow needs no GPU, PyTorch or embedding files.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r notebooks/requirements.txt
jupyter lab notebooks
```

The notebooks open in `supplementary` mode. They calculate quantities supported by the workbooks, including candidate selection, recovery at ranking cutoffs, GO term rankings and multiple-testing adjustment. Where the workbooks contain only summary statistics, the notebooks display those estimates. Set `source = "local"` in the first code cell to analyze your own training outputs after completing the [corresponding stages](experiments/README.md#explore-the-results).

## Model setup

Install the full dependencies in a Python 3.12 environment. Download `go_term_embeddings_GO-2025-10-10_3072d.pickle` from [Zenodo](https://doi.org/10.5281/zenodo.25402546) to `data/embeddings/`. Verify the file before loading it.

```bash
python -m pip install -r requirements.txt
python data/verify.py --embeddings main
python -m data.prepare
```

## Prediction

After model setup, place `IFSoT-discovery-weights.zip` from the accompanying software archive in the repository root.

```bash
python -m zipfile -e IFSoT-discovery-weights.zip .
python predict.py --ensemble --genes TGFB2 NLGN1
```

The ten discovery models use seeds 42–51 and 12 training epochs. Omit `--ensemble` to use seed 42. Use `--checkpoint PATH` for a single full IFSoT checkpoint trained with the main vocabulary. Omit `--genes` to export all 12,582 genes. CPU and CUDA are supported.

- `outputs/predictions/gene_scores.tsv` gives the scores and rank by mean score across the full graph, including labeled genes.
- `outputs/predictions/go_term_rankings.tsv` gives GO term ranks by attention, summarized across the selected models. These ranks guide follow-up analyses and do not measure causal effects.

The paper's discovery analysis ranks 10,528 eligible genes separately in each run and applies three consistency criteria. Use [Notebook 05](notebooks/05_candidate_characterization.ipynb) to reconstruct the 55 candidates. Full-graph ranks use a different denominator.

## Training and evaluation

For a short check, train two folds for one epoch and reload both checkpoints.

```bash
python train.py --rounds 1 --folds 2 --epochs 1 --out-dir outputs/smoke
python -m experiments.benchmark --evaluate --folder outputs/smoke
```

For the ten repeats of five-fold cross-validation, run the following after model setup.

```bash
python train.py
python -m experiments.benchmark --evaluate
```

The evaluation command reconstructs the validation folds from the split seeds and compares the new scores with training-time metrics. It writes `validation_scores.tsv.gz` in the evaluated model directory, alongside `fold_metrics.tsv`. Both steps use locally trained models. The study used validation average precision for checkpoint selection and performance reporting. The reference means for IFSoT are 0.859 AUPRC, 0.894 AUROC and 0.771 within-count macro AUROC.

See the [experiment guide](experiments/README.md) for baseline comparisons, perturbations, data restrictions, temporal evaluation and discovery. Historical CGC releases and other [additional inputs](data/INPUTS.md) must be obtained separately.

## License

The [MIT License](LICENSE) applies to the code. Third-party data retain their original terms. See [data attribution](data/README.md#attribution).
