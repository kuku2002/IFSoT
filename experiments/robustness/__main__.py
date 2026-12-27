#!/usr/bin/env python3
"""Evaluate robustness to missing multi-omics data and limited training labels."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import torch

from .config import (
    ROOT,
    ALIAS,
    BASE_SEED,
    DATA_DIR,
    FOLDS,
    GONULL_RESULTS,
    LABEL_BUDGETS,
    MASK_RATES,
    METHODS,
    MODALITY_ORDER,
    PANELS,
    REUSE_MAIN,
    ROUNDS,
    fold_dir,
    gonull_job_dir,
    job_dir,
    label_condition,
    mask_condition,
)
from .features import (
    apply_gene_mask,
    apply_modality_mask,
    original_has_omics,
)
from .labels import (
    generate_label_subsets,
    load_label_subsets,
    save_label_subsets,
)
from .masks import (
    generate_gene_masks,
    load_gene_masks,
    masked_genes,
    save_gene_masks,
)
from .preds import fold_complete, preds_path, save_preds, write_fold_row
from .trainers import (
    HGDCCache,
    MODIGCache,
    run_emogi,
    run_hgdc,
    run_ifsot,
    run_modig,
)
from ifsot.dataset import GO_NULL_MODES, GO_NULL_SEED, apply_go_null, load_dataset


def _artifacts_ready() -> bool:
    return (DATA_DIR / "gene_masks.npz").is_file() and (
        DATA_DIR / "label_subsets.json"
    ).is_file()


def prepare(data=None, *, require_data: bool = True):
    mask_path = DATA_DIR / "gene_masks.npz"
    label_path = DATA_DIR / "label_subsets.json"
    if data is None and (require_data or not _artifacts_ready()):
        print("loading dataset...", flush=True)
        data = load_dataset()
    if data is not None and not mask_path.is_file():
        payload = generate_gene_masks(data.graphs.multiomics.numpy())
        save_gene_masks(payload)
        print(
            f"wrote {mask_path} maskable={payload['n_maskable']}",
            flush=True,
        )
    if data is not None and not label_path.is_file():
        labeled = data.labeled_indices()
        y = data.labels[labeled].numpy()
        save_label_subsets(generate_label_subsets(labeled, y))
        print(f"wrote {label_path}", flush=True)
    if not _artifacts_ready():
        raise FileNotFoundError(f"missing Figure 4 artifacts under {DATA_DIR}")
    masks = load_gene_masks()
    labels = load_label_subsets()
    return data, masks, labels


def conditions_for(panel: str) -> list[str]:
    if panel in {"4a", "4b"}:
        return [mask_condition(rate) for rate in MASK_RATES]
    if panel == "4d":
        return list(MODALITY_ORDER)
    if panel == "4c":
        return [label_condition(budget) for budget in LABEL_BUDGETS]
    if panel == "4e":
        return ["both75_20"]
    raise ValueError(panel)


def parse_rate(condition: str) -> int:
    if condition.startswith("mask"):
        return int(condition.replace("mask", ""))
    if condition in {"omics_limited", "both75_20"}:
        return 75
    return 0


def parse_budget(panel: str, condition: str):
    if panel == "4c":
        return (
            "all" if condition == "labels_all" else int(condition.replace("labels", ""))
        )
    if panel == "4e" and condition in {"labels_limited", "both75_20"}:
        return 20
    return "all"


def is_train(panel: str, condition: str) -> bool:
    if panel == "4b":
        return False
    if (panel, condition) in REUSE_MAIN:
        return False
    return True


def build_features(
    orig: np.ndarray, masks: dict, panel: str, condition: str, repeat: int
):
    gene_idx = np.zeros(0, dtype=np.int64)
    if panel in {"4a", "4b"}:
        gene_idx = masked_genes(masks, repeat, parse_rate(condition))
        return apply_gene_mask(orig, gene_idx), gene_idx
    if panel == "4d":
        return apply_modality_mask(orig, condition), gene_idx
    if panel == "4e" and condition == "both75_20":
        gene_idx = masked_genes(masks, repeat, 75)
        return apply_gene_mask(orig, gene_idx), gene_idx
    return orig.copy(), gene_idx


def train_ids_for(
    labels: dict, panel: str, condition: str, repeat: int, fold: int
) -> list[int]:
    rec = labels["folds"][f"r{repeat:02d}_f{fold:02d}"]
    budget = parse_budget(panel, condition)
    key = "all" if budget == "all" else str(int(budget))
    return rec["subsets"][key]


def val_ids_for(labels: dict, repeat: int, fold: int) -> list[int]:
    return labels["folds"][f"r{repeat:02d}_f{fold:02d}"]["val_ids"]


def reuse_source(panel: str, condition: str) -> tuple[str, str] | None:
    if (panel, condition) in ALIAS:
        return ALIAS[(panel, condition)]
    if (panel, condition) in REUSE_MAIN:
        return ("4b", "mask0")
    return None


def copy_fold_preds(src: Path, dest: Path) -> bool:
    if not src.is_file():
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.resolve() != src.resolve():
        shutil.copy2(src, dest)
    return True


def run_fold(
    method: str, session: "Session", panel: str, condition: str, repeat: int, fold: int
) -> None:
    seed = BASE_SEED + repeat - 1
    job = session.job(panel, method, condition)
    dest = fold_dir(job, repeat, seed, fold) / "preds.npz"
    if fold_complete(dest, job / "fold_metrics.tsv", repeat, fold):
        print(f"skip existing {dest.relative_to(ROOT)}", flush=True)
        return
    source = None if session.go_null else reuse_source(panel, condition)
    if source is not None and panel != "4b":
        src = preds_path(source[0], method, source[1], repeat, seed, fold)
        if copy_fold_preds(src, dest):
            blob = np.load(dest)
            from ifsot.metrics import auroc_auprc

            auroc, auprc = auroc_auprc(blob["y"], blob["score"])
            write_fold_row(
                job / "fold_metrics.tsv",
                {
                    "repeat": repeat,
                    "fold": fold,
                    "split_seed": seed,
                    "panel": panel,
                    "method": method,
                    "condition": condition,
                    "best_epoch": 0,
                    "auroc": auroc,
                    "auprc": auprc,
                    "reused": f"{source[0]}/{source[1]}",
                },
            )
            print(
                f"reused {src.relative_to(ROOT)} -> {dest.relative_to(ROOT)}",
                flush=True,
            )
            return
    features, gene_mask = build_features(
        session.orig, session.masks, panel, condition, repeat
    )
    train_ids = train_ids_for(session.labels, panel, condition, repeat, fold)
    val_ids = val_ids_for(session.labels, repeat, fold)
    train = True if session.go_null else is_train(panel, condition)
    out_dir = dest.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"{method} {panel}/{condition} round {repeat}/{ROUNDS} fold {fold}/{FOLDS} "
        f"{'train' if train else 'eval'} n_train={len(train_ids)} n_val={len(val_ids)} "
        f"n_masked={int(gene_mask.size)}",
        flush=True,
    )
    kwargs = dict(
        data=session.data,
        features=features,
        train_ids=train_ids,
        val_ids=val_ids,
        device=session.device,
        train=train,
        repeat=repeat,
        seed=seed,
        fold=fold,
        out_dir=out_dir,
    )
    if method == "ifsot":
        result = run_ifsot(**kwargs)
    elif method == "emogi":
        result = run_emogi(**kwargs)
    elif method == "hgdc":
        result = run_hgdc(cache=session.hgdc(), **kwargs)
    elif method == "modig":
        result = run_modig(cache=session.modig(), **kwargs)
    else:
        raise ValueError(method)
    gene_flag = np.zeros(session.has_omics.shape[0], dtype=bool)
    if gene_mask.size:
        gene_flag[gene_mask] = True
    save_preds(
        dest,
        gene_idx=result["gene_idx"],
        y=result["y"],
        score=result["score"],
        has_omics=session.has_omics,
        masked=gene_flag,
        alpha=result.get("alpha"),
    )
    write_fold_row(
        job / "fold_metrics.tsv",
        {
            "repeat": repeat,
            "fold": fold,
            "split_seed": seed,
            "panel": panel,
            "method": method,
            "condition": condition,
            "best_epoch": result["best_epoch"],
            "auroc": result["auroc"],
            "auprc": result["auprc"],
            "reused": "",
        },
    )
    print(
        f"  saved AUPRC={result['auprc']:.4f} AUROC={result['auroc']:.4f} -> {dest.relative_to(ROOT)}",
        flush=True,
    )
    if session.device.type == "cuda":
        torch.cuda.empty_cache()


class Session:
    def __init__(
        self,
        device: torch.device,
        data,
        masks: dict,
        labels: dict,
        go_null: str | None = None,
    ):
        self.device = device
        self.data = data
        self.masks = masks
        self.labels = labels
        self.go_null = go_null
        self.orig = data.graphs.multiomics.numpy()
        self.has_omics = original_has_omics(self.orig)
        self._hgdc = None
        self._modig = None

    def job(self, panel: str, method: str, condition: str) -> Path:
        if self.go_null:
            return gonull_job_dir(self.go_null, condition)
        return job_dir(panel, method, condition)

    def hgdc(self) -> HGDCCache:
        if self._hgdc is None:
            self._hgdc = HGDCCache(self.orig, self.data.graphs.ppi_edge_index)
        return self._hgdc

    def modig(self) -> MODIGCache:
        if self._modig is None:
            self._modig = MODIGCache(self.data, self.device)
        return self._modig


def run(
    method: str,
    panels: list[str],
    conditions: list[str] | None,
    device: torch.device,
    repeats: list[int] | None = None,
    folds: list[int] | None = None,
    go_null: str | None = None,
) -> None:
    data, masks, labels = prepare()
    if go_null:
        if method != "ifsot":
            raise ValueError("GO-null stress retraining is implemented for IFSoT only")
        print(f"apply_go_null mode={go_null} seed={GO_NULL_SEED}", flush=True)
        data = apply_go_null(data, go_null, seed=GO_NULL_SEED)
        print(f"write under {GONULL_RESULTS / go_null}", flush=True)
    session = Session(device, data, masks, labels, go_null=go_null)
    wanted = []
    for panel in panels:
        conds = conditions_for(panel) if conditions is None else conditions
        for condition in conds:
            if condition not in conditions_for(panel):
                raise ValueError(f"unknown condition {condition} for {panel}")
            wanted.append((panel, condition))
    repeat_ids = repeats or list(range(1, ROUNDS + 1))
    fold_ids = folds or list(range(1, FOLDS + 1))
    for panel, condition in wanted:
        for repeat in repeat_ids:
            for fold in fold_ids:
                run_fold(method, session, panel, condition, repeat, fold)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Figure 4 missingness / limited labels"
    )
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--panel", nargs="+", default=["all"], choices=[*PANELS, "all"])
    parser.add_argument("--condition", nargs="*", default=None)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--repeat", type=int, nargs="*", default=None)
    parser.add_argument("--fold", type=int, nargs="*", default=None)
    parser.add_argument("--go-null", default="none", choices=("none", *GO_NULL_MODES))
    args = parser.parse_args()
    if args.prepare_only:
        prepare(require_data=False)
        print(
            f"ready {DATA_DIR / 'gene_masks.npz'} {DATA_DIR / 'label_subsets.json'}",
            flush=True,
        )
        return
    panels = list(PANELS) if "all" in args.panel else list(args.panel)
    go_null = None if args.go_null == "none" else args.go_null
    run(
        args.method,
        panels,
        args.condition,
        torch.device(args.device),
        repeats=args.repeat,
        folds=args.fold,
        go_null=go_null,
    )


if __name__ == "__main__":
    main()
