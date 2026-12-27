# Candidate discovery and biological follow-up

Start with [Notebook 05](../../notebooks/05_candidate_characterization.ipynb) and [Notebook 06](../../notebooks/06_functional_interpretation.ipynb) to explore the supplementary workbooks for Figure 6. For a new analysis, run the following stages from the repository root after preparing the [required inputs](../../data/INPUTS.md).

| Stage | Analysis | Entry points |
| --- | --- | --- |
| `discovery` | Train ten full-label models and select candidates by rank consistency | [Training](train.py), [selection and GO term ranks](selection.py) |
| `evidence` | Compare external record counts against uniform and GO count-matched samples, repeat under stricter criteria and test Hallmark enrichment | [External evidence](external_evidence.py), [sensitivity](evidence_sensitivity.py), [enrichment](enrichment.py) |
| `depmap` | Summarize dependency across cancer models | [DepMap analysis](depmap/analyze.py) |
| `expression` | Score selected programs and evaluate expression associations in independent datasets | [Preparation](expression/prepare_data.py), [primary and adjusted analyses](expression/analyze.py) |

Preview each stage with `python -m experiments discovery`, replacing `discovery` with the desired stage. Add `--execute` to run it. The discovery stage requires the CGC v104 file. The expression stage uses a separate environment. See the [full instructions](../README.md#candidate-selection-and-follow-up) for input downloads and the optional online KEGG query.

## Inspect the results

In local mode, [Notebook 05](../../notebooks/05_candidate_characterization.ipynb) checks dependency counts against model-level probabilities and ranks measured candidates by dependency prevalence. [Notebook 06](../../notebooks/06_functional_interpretation.ipynb) compares the primary and adjusted correlations for colorectal tumors. Both notebooks also work with the article workbooks alone.

The ten discovery runs use seeds 42–51. A gene qualifies if its mean rank is at most 105, it ranks in the top 105 in at least eight runs and its worst rank is at most 526. The rankings in Supplementary Data 4 yield 55 candidates from 10,528 eligible genes. The case studies examine TGFB2 and NLGN1.
