"""Run reproducible experiment plans from the repository root."""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


def run_commands(commands, execute=None):
    if execute is None:
        parser = argparse.ArgumentParser(
            description="Preview commands or run with --execute."
        )
        parser.add_argument("--execute", action="store_true")
        execute = parser.parse_args().execute
    for command in commands:
        print("python", command, flush=True)
        if execute:
            subprocess.run(
                [sys.executable, *shlex.split(command)],
                cwd=Path(__file__).resolve().parents[1],
                check=True,
            )
