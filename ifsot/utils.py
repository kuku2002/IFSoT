"""Load the versioned model settings shared by training and inference."""

from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


@lru_cache
def settings(name: str) -> dict:
    with (ROOT / "configs" / f"{name}.yaml").open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)
