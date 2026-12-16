"""Export only project-trained Stage 2 components to a verified release archive.

The frozen Fast-RUA backbone, simulator assets and demonstrations are excluded.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import torch

KEYS = {
    "grounded": {"seed", "matrix", "visual", "controller", "plain", "robust"},
    "anchored": {"seed", "models"},
    "relative": {"seed", "matrix", "visual", "controller", "readout", "grounded_sha256",
                 "anchored_sha256", "training_source_sha256"},
    "text": {"seed", "model"},
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    for kind in KEYS:
        p.add_argument("--" + kind, type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists() or a.manifest.exists():
        raise ValueError("Use new output files")
    entries = []
    for kind, allowed in KEYS.items():
        folder = getattr(a, kind)
        for seed in (7, 19, 31):
            path = folder / f"seed_{seed}.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if set(checkpoint) != allowed or checkpoint["seed"] != seed:
                raise ValueError("Unexpected checkpoint structure: " + kind)
            entries.append({"kind": kind, "seed": seed, "archive_name": f"{kind}/seed_{seed}.pt",
                            "bytes": path.stat().st_size, "sha256": digest(path)})
    manifest = {"format": 1, "scope": "Project-trained components only",
                "excluded": ["frozen agent backbone", "simulator assets", "demonstrations"], "entries": entries}
    with zipfile.ZipFile(a.output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for entry in entries:
            path = getattr(a, entry["kind"]) / f'seed_{entry["seed"]}.pt'
            archive.write(path, entry["archive_name"])
        archive.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
    with zipfile.ZipFile(a.output) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive integrity check failed")
        for entry in entries:
            data = archive.read(entry["archive_name"])
            if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise ValueError("Archive checksum mismatch")
    manifest["archive_sha256"] = digest(a.output)
    manifest["archive_bytes"] = a.output.stat().st_size
    with a.manifest.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    print("Verified", len(entries), "project-trained checkpoints")


if __name__ == "__main__":
    main()
