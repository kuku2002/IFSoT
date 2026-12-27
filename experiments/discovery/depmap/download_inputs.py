"""Download the five DepMap 24Q4 files and verify each file before analysis."""

import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

root = Path(__file__).resolve().parent
sources = root / "sources"


def verify(path, record):
    if path.stat().st_size != record["bytes"]:
        raise ValueError(f"Incorrect size for {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
            raise ValueError(f"Unexpected checksum for {path}")


if __name__ == "__main__":
    sources.mkdir(exist_ok=True)
    for item in json.loads((root / "source_manifest.json").read_text()):
        target = sources / item["file"]
        if target.exists():
            verify(target, item)
            continue
        part = target.with_suffix(".csv.part")
        with (
            urllib.request.urlopen(item["url"], timeout=120) as response,
            part.open("wb") as stream,
        ):
            shutil.copyfileobj(response, stream)
        verify(part, item)
        part.rename(target)
        print(target.name, "verified")
