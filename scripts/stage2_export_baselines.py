"""Package verified inference sidecars for the replicated Stage 1 baselines."""
import argparse
import json
from pathlib import Path
import tempfile
import zipfile

import torch
from export_policies import export, sha256

ARMS = ("latent", "text", "structured")
SEEDS = (19, 31)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists() or a.manifest.exists():
        raise ValueError("Use new archive and manifest paths")
    torch.set_num_threads(2)
    entries = {}
    with tempfile.TemporaryDirectory(dir=a.output.parent) as temp:
        temp = Path(temp)
        for seed in SEEDS:
            for arm in ARMS:
                source = a.root / f"stage2_replicated_train_s{seed}_001" / arm / "best.pt"
                target = temp / f"{arm}_s{seed}.pt"
                info = export(source, target, arm)
                if info["seed"] != seed:
                    raise ValueError("Checkpoint seed mismatch")
                entries[f"{arm}/seed_{seed}.pt"] = info
        with zipfile.ZipFile(a.output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for seed in SEEDS:
                for arm in ARMS:
                    z.write(temp / f"{arm}_s{seed}.pt", f"{arm}/seed_{seed}.pt")
            z.writestr("manifest.json", json.dumps(entries, indent=2) + "\n")
        with zipfile.ZipFile(a.output) as z:
            if z.testzip() is not None:
                raise ValueError("Archive integrity check failed")
            import hashlib
            for name, info in entries.items():
                if hashlib.sha256(z.read(name)).hexdigest() != info["export_sha256"]:
                    raise ValueError("Archive checksum mismatch")
    report = {"format": "ACAA Stage 1 baseline replication sidecars v1", "policies": entries,
              "archive_sha256": sha256(a.output), "archive_bytes": a.output.stat().st_size}
    with a.manifest.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print("Verified", len(entries), "replicated baseline sidecars")


if __name__ == "__main__":
    main()
