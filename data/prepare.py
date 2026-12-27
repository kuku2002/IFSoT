"""Connect the benchmark inputs to the study workflows without editing source files."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shutil
import argparse
from ifsot.preprocessing import build_go_sequences
from ifsot.dataset import DATA_DIR as data


def copy_input(source, target):
    if target.is_file():
        return
    if not source.is_file():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--temporal", action="store_true")
    args = parser.parse_args()
    public = data
    for folder, filename in [
        ("graph", "string_SYMBOLS_highconf.tsv"),
        ("feature", "multiomics_features.tsv"),
        ("label", "pancan_genelist_for_train.tsv"),
    ]:
        copy_input(public / "raw" / filename, data / folder / filename)
    for path in ["results", "analysis/cache", "analysis/figures/supplementary"]:
        (data.parent / path).mkdir(parents=True, exist_ok=True)
    if args.temporal:
        from data.prepare_temporal_slice import main as historical

        historical()
        return
    dest = data / "processed"
    files = ["go_gene_names.npy", "go_masks.npy", "go_sequences.npy", "go_vocab.json"]
    if not all((dest / f).exists() for f in files):
        if any((dest / f).exists() for f in files):
            raise FileExistsError(
                "Incomplete GO inputs. Move the partial files aside before preparing them again."
            )
        build_go_sequences(
            obo_path=data / "raw/go.obo",
            gaf_path=public / "raw/goa_human.gaf.gz",
            ppi_path=data / "graph/string_SYMBOLS_highconf.tsv",
            out_dir=dest,
            all_symbols=True,
            expected_obo="releases/2025-10-10",
        )
    import numpy as np
    import json

    shape = np.load(dest / "go_masks.npy", mmap_mode="r").shape
    tokens = len(json.loads((dest / "go_vocab.json").read_text()))
    if shape != (42597, 265) or tokens != 18852:
        raise ValueError(
            f"Unexpected human GO release or partial cache: shape={shape}, tokens={tokens}. Check the October 2025 inputs."
        )
    print("Main inputs ready")


if __name__ == "__main__":
    main()
