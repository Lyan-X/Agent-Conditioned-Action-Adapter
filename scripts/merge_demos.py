"""Combine disjoint demonstration collections without changing their provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    manifests = [json.loads((d / "manifest.json").read_text()) for d in args.inputs]
    for field in ("suite", "task", "expert", "policy_observations"):
        if len({m[field] for m in manifests}) != 1:
            raise ValueError("Incompatible " + field)
    seen = set()
    for m in manifests:
        for row in m["records"]:
            key = (row["initial"], row["descriptor"])
            if key in seen:
                raise ValueError("Duplicate demonstration")
            seen.add(key)
    args.output.mkdir(parents=True, exist_ok=False)
    for name in ("demos", "scenes"):
        (args.output / name).mkdir()
    records, sources = [], []
    for directory, manifest in zip(args.inputs, manifests):
        for row in manifest["records"]:
            shutil.copy2(directory / "demos" / row["demo"], args.output / "demos" / row["demo"])
            scene = f'{row["initial"]:03}.png'
            if not (args.output / "scenes" / scene).exists():
                shutil.copy2(directory / "scenes" / scene, args.output / "scenes" / scene)
        records.extend(manifest["records"])
        sources.append({"run": directory.name, "manifest_sha256": hashlib.sha256(
            (directory / "manifest.json").read_bytes()).hexdigest()})
    result = {**manifests[0], "records": records, "source_manifests": sources}
    (args.output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
