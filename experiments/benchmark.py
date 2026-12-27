"""Train the benchmark models or evaluate local IFSoT checkpoints."""

import argparse
from pathlib import Path

from experiments import run_commands

ROOT = Path(__file__).resolve().parents[1]


commands = [
    "train.py",
    "-m baselines.emogi",
    "-m baselines.hgdc",
    "-m baselines.modig --views full",
    "-m baselines.modig --views ppi_go",
]


def evaluate_checkpoints(folder, device):
    """Score the held-out fold of each locally selected checkpoint."""
    import numpy as np
    import pandas as pd
    import torch
    from ifsot.dataset import load_dataset
    from ifsot.metrics import macro_by_term_count
    from ifsot.model import IFSoT
    from ifsot.training import BATCH_SIZE, evaluate
    from sklearn.model_selection import StratifiedKFold

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    data = load_dataset()
    graph = data.graphs.to(device)
    model = IFSoT(
        data.embeddings,
        data.sequences.size(1),
        n_omics=graph.multiomics.size(1),
        n_terms=graph.n_terms,
    ).to(device)
    ids = data.labeled_indices()
    labels = data.labels[ids].numpy()
    metrics = pd.read_csv(folder / "fold_metrics.tsv", sep="\t")
    if metrics.empty or metrics.duplicated(["repeat", "fold"]).any():
        raise ValueError("Expected distinct validation folds")
    rows, differences = [], []
    n_folds = int(metrics.fold.max())
    for _, block in metrics.groupby("repeat"):
        if (
            sorted(block.fold) != list(range(1, n_folds + 1))
            or block.split_seed.nunique() != 1
        ):
            raise ValueError(
                "Each repeat must contain a complete set of folds with one split seed"
            )
    for m in metrics.itertuples():
        path = (
            folder
            / f"round_{m.repeat:02d}_seed_{m.split_seed}"
            / f"fold_{m.fold:02d}/model.pt"
        )
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["state_dict"])
        splitter = StratifiedKFold(n_folds, shuffle=True, random_state=m.split_seed)
        positions = list(splitter.split(ids, labels))[m.fold - 1][1]
        loader = data.loader(
            [ids[i] for i in positions], batch_size=BATCH_SIZE, shuffle=False
        )
        roc, ap, idx, y, scores = evaluate(model, loader, device, graph)
        counts = data.masks[idx].sum(dim=1).numpy()
        macro = macro_by_term_count(y, scores, counts)
        differences.append(
            [ap - m.auprc, roc - m.auroc, macro["macro_auroc"] - m.macro_auroc]
        )
        rows.append(
            pd.DataFrame(
                dict(
                    repeat=m.repeat,
                    fold=m.fold,
                    gene=np.array(data.genes)[idx],
                    label=y,
                    score=scores.astype(float),
                    go_count=counts,
                )
            )
        )
    pd.concat(rows).to_csv(folder / "validation_scores.tsv.gz", sep="\t", index=False)
    print(
        "Maximum absolute differences from training-time AUPRC, AUROC and within-count AUROC",
        np.max(np.abs(differences), axis=0),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--train", action="store_true", help="Run IFSoT and graph baselines"
    )
    action.add_argument(
        "--evaluate", action="store_true", help="Re-score local IFSoT checkpoints"
    )
    parser.add_argument("--folder", type=Path, default=ROOT / "results/ifsot-10x5CV")
    parser.add_argument("--device", help="Override the default PyTorch device")
    args = parser.parse_args()
    if args.evaluate:
        evaluate_checkpoints(args.folder, args.device)
    else:
        run_commands(
            [f"{cmd} --device {args.device}" for cmd in commands]
            if args.device
            else commands,
            args.train,
        )
