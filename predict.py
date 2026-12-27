"""Score genes in the study graph using one checkpoint or the ten discovery models."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from experiments.discovery.train import GO_SLICES, parse_obo_meta, score_all
from ifsot.dataset import load_dataset
from ifsot.model import IFSoT

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--ensemble", action="store_true")
    parser.add_argument(
        "--genes", nargs="+", help="Restrict the output to these symbols."
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/predictions")
    args = parser.parse_args()
    files = [ROOT / "weights" / f"model_seed{i}.pt" for i in range(42, 52)]
    if not args.ensemble:
        files = [args.checkpoint or files[0]]
    for file in files:
        if not file.is_file():
            parser.error(
                f"Missing {file}. Extract the weights archive or specify --checkpoint."
            )
    data = load_dataset()
    if args.genes:
        missing = set(args.genes).difference(data.genes)
        if missing:
            parser.error(f"Outside the study graph: {sorted(missing)}")
    config = GO_SLICES["main"]
    ids = {int(v): k for k, v in json.loads(config["vocab"].read_text()).items()}
    meta = parse_obo_meta(config["obo"])
    graph = data.graphs.to(args.device)
    model = IFSoT(
        data.embeddings,
        data.sequences.size(1),
        n_omics=graph.multiomics.size(1),
        n_terms=graph.n_terms,
    ).to(args.device)
    genes = pd.DataFrame({"gene": data.genes})
    terms = []
    cols = []
    for file in files:
        state = torch.load(file, map_location="cpu", weights_only=True)
        model.load_state_dict(state["state_dict"])
        prob, _, rows = score_all(model, data, data.labels, graph, args.device, ids)
        col = f"score_{file.stem}"
        genes[col] = prob
        cols.append(col)
        t = pd.DataFrame(rows, columns=["gene", "go_id", "attention", "rank"])
        if args.genes:
            t = t[t.gene.isin(args.genes)]
        terms.append(t[["gene", "go_id", "rank"]])
        print("Scored", file.name, flush=True)
    genes["mean_score"] = genes[cols].mean(axis=1)
    genes["universe_rank"] = genes.mean_score.rank(
        method="first", ascending=False
    ).astype(int)
    if args.genes:
        genes = genes[genes.gene.isin(args.genes)]
    ranks = (
        pd.concat(terms)
        .groupby(["gene", "go_id"])
        .agg(median_rank=("rank", "median"), mean_rank=("rank", "mean"))
        .reset_index()
    )
    ranks["name"] = ranks.go_id.map(lambda x: meta.get(x, ("",))[0])
    args.out_dir.mkdir(exist_ok=True, parents=True)
    genes.sort_values("universe_rank").to_csv(
        args.out_dir / "gene_scores.tsv", sep="\t", index=False
    )
    ranks.sort_values(["gene", "median_rank", "mean_rank", "go_id"]).to_csv(
        args.out_dir / "go_term_rankings.tsv", sep="\t", index=False
    )


if __name__ == "__main__":
    main()
