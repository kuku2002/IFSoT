#!/usr/bin/env python3
"""Train IFSoT, an architectural variant, or a count-preserving control."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ifsot.dataset import EMBED_NULL_MODES, EMBED_NULL_SEED, GO_NULL_MODES, GO_NULL_SEED
from ifsot.model import VARIANTS
from ifsot.training import EPOCHS, FOLDS, ROUNDS, run
from ifsot.utils import ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--folds", type=int, default=FOLDS)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--variant", choices=VARIANTS, default="full")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--go-null", choices=GO_NULL_MODES)
    group.add_argument("--embed-null", choices=EMBED_NULL_MODES)
    parser.add_argument("--null-seed", type=int)
    args = parser.parse_args()
    control = "go_null" if args.go_null else "embed_null" if args.embed_null else None
    mode = args.go_null or args.embed_null
    if control and args.variant not in ("full", "gfe_only"):
        parser.error("Controls require full or gfe_only.")
    if args.null_seed is not None and not control:
        parser.error("--null-seed requires an annotation or embedding control.")
    seed = args.null_seed
    if seed is None:
        seed = GO_NULL_SEED if args.go_null else EMBED_NULL_SEED
    name = "ifsot" if args.variant == "full" else f"ablation_{args.variant}"
    if control:
        name += f"-{control}-{mode}"
    if args.variant == "full":
        name += "-10x5CV"
    out = args.out_dir or ROOT / "results" / name
    run(
        args.epochs,
        args.rounds,
        args.folds,
        torch.device(args.device),
        out,
        variant=args.variant,
        control=control,
        mode=mode,
        null_seed=seed,
    )


if __name__ == "__main__":
    main()
