"""Perturb annotation lists or embeddings for IFSoT and the gene function encoder."""

from experiments import run_commands

commands = []
for model in ("full", "gfe_only"):
    for mode in ("within_count", "random_marginal"):
        commands.append(f"train.py --variant {model} --go-null {mode}")
    for mode in ("shuffled", "random"):
        commands.append(f"train.py --variant {model} --embed-null {mode}")


if __name__ == "__main__":
    run_commands(commands)
