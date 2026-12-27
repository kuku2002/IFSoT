"""Check input files against the published manifest before preprocessing."""

from pathlib import Path
import argparse
import hashlib
import json

DATA = Path(__file__).resolve().parent


def verify(path, record):
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != record["bytes"]:
        raise ValueError(f"Unexpected file size for {path.name}")
    with path.open("rb") as fh:
        checksum = hashlib.file_digest(fh, "sha256").hexdigest()
    if checksum != record["sha256"]:
        raise ValueError(f"Checksum mismatch for {path.name}")
    print(f"OK  {path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", choices=["main", "temporal", "both"])
    args = parser.parse_args()
    manifest = json.loads((DATA / "manifest.json").read_text())
    for filename, record in manifest["files"].items():
        verify(DATA / filename, record)
    for choice, key in [
        ("main", "external_embedding"),
        ("temporal", "external_temporal_embedding"),
    ]:
        if args.embeddings in (choice, "both"):
            record = manifest[key]
            verify(DATA / "embeddings" / record["file"], record)
