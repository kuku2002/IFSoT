"""Print an experiment plan, or run it explicitly with --execute."""

import argparse

from experiments import run_commands


from experiments.ablation import commands as ablations
from experiments.benchmark import commands as benchmark
from experiments.go_controls import commands as controls


models = ("ifsot", "hgdc", "emogi")


def restriction(panel):
    return [
        f"-m experiments.robustness --method {method} --panel {panel}"
        for method in models
    ]


plans = {
    "benchmark": benchmark,
    "tabular": ["-m baselines.tabular", "-m baselines.count_augmentation"],
    "ablations": ablations,
    "controls": controls,
    "masking": restriction("4a 4b"),
    "label-budgets": restriction("4c"),
    "modalities": restriction("4d"),
    "joint": restriction("4e"),
    "stress-controls": [
        f"-m experiments.robustness --method ifsot --go-null within_count --panel {panel} --condition {conditions}"
        for panel, conditions in [
            ("4a", "mask75 mask100"),
            ("4c", "labels20"),
            ("4e", "both75_20"),
        ]
    ],
    "temporal": [f"-m experiments.temporal --method {method}" for method in models],
    "discovery": [
        "-m experiments.discovery --go main --epochs 12 --n-seeds 10",
        "-m experiments.discovery.selection",
    ],
    "evidence": [
        "-m experiments.discovery.external_evidence",
        "-m experiments.discovery.evidence_sensitivity",
        "-m experiments.discovery.enrichment",
    ],
    "depmap": ["experiments/discovery/depmap/analyze.py"],
    "expression": [
        "experiments/discovery/expression/prepare_data.py",
        "experiments/discovery/expression/analyze.py",
    ],
}
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", choices=list(plans))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    for stage in args.stages:
        run_commands(plans[stage], args.execute)
