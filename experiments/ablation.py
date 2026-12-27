"""Train the five architectural variants on the benchmark folds."""

from experiments import run_commands

commands = [
    f"train.py --variant {v}"
    for v in ("gfe_only", "me_only", "ppi_only", "no_cross_attn", "no_go_prop")
]

if __name__ == "__main__":
    run_commands(commands)
