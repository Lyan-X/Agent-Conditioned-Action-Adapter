"""Fetch and verify only the two small, locked official OFT components."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

from .oft_assets import REPOSITORY, REVISION

COMPONENTS = (
    "action_head--300000_checkpoint.pt",
    "proprio_projector--300000_checkpoint.pt",
)


def records_for(lock):
    if lock["repository"] != REPOSITORY or lock["revision"] != REVISION:
        raise ValueError("Unexpected model identity")
    records = {r["name"]: r for r in lock["files"]}
    for name in COMPONENTS:
        r = records.get(name, {})
        if not r.get("sha256") or not 0 < r.get("bytes", 0) <= 310_000_000:
            raise ValueError("Missing or oversized component: " + name)
    return [records[name] for name in COMPONENTS]


def verify_file(path, record):
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    if size != record["bytes"] or digest.hexdigest() != record["sha256"]:
        raise ValueError("Component integrity mismatch: " + record["name"])
    return digest.hexdigest()


def fetch(lock, output):
    records = records_for(lock)
    output.mkdir(parents=True, exist_ok=False)
    for record in records:
        name = record["name"]
        url = "https://huggingface.co/" + REPOSITORY + "/resolve/" + REVISION + "/" + name
        target = output / name
        size = 0
        with urllib.request.urlopen(url, timeout=120) as response, target.open("xb") as f:
            for chunk in iter(lambda: response.read(4 * 1024 * 1024), b""):
                size += len(chunk)
                if size > record["bytes"]:
                    raise ValueError("Oversized response: " + name)
                f.write(chunk)
        verify_file(target, record)
        print("Verified", name, size, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lock", required=True)
    p.add_argument("--output-dir", required=True)
    a = p.parse_args()
    lock = json.loads(Path(a.lock).read_text(encoding="utf-8"))
    fetch(lock, Path(a.output_dir).resolve())


if __name__ == "__main__":
    main()
