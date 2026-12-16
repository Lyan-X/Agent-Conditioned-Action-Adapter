"""Recreate validated spatial layouts for fresh agent tool-call capture."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from libero_runtime import LiberoScene
from stage2_spatial_v5 import transform


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layouts", type=Path, required=True)
    p.add_argument("--variant", choices=("translate", "bowl_shift", "identity_swap"), required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    manifest = json.loads((a.layouts / a.variant / "manifest.json").read_text())
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "scenes").mkdir()
    scene = LiberoScene(manifest["task"])
    records = []
    try:
        for row in manifest["rows"]:
            initial = row["initial"]
            if row["layout_issue"]:
                continue
            transform(scene, initial, a.variant)
            positions = np.array([scene.position(n) for n in manifest["object_order"]])
            if not np.allclose(positions, row["positions"], atol=1e-5):
                raise ValueError("Recreated layout differs")
            image, _ = scene.observation()
            reference = np.asarray(Image.open(a.layouts / a.variant / "images" / f"{initial:03}.png").convert("RGB"))
            if not np.array_equal(image, reference):
                raise ValueError("Recreated observation differs")
            full = scene.image()
            full.save(a.output / "scenes" / f"{initial:03}.png")
            image_hash = hashlib.sha256(np.asarray(full).tobytes()).hexdigest()
            for descriptor, target in row["targets"].items():
                label = "near" if descriptor.startswith("closer") else "far"
                records.append({"initial": initial, "split": "test", "descriptor": descriptor,
                    "target": target, "image_sha256": image_hash, "demo": f"{initial:03}_{label}.npz",
                    "outcome": row["expert"][descriptor]["outcome"]})
            print("recreated", initial, flush=True)
    finally:
        scene.close()
    (a.output / "manifest.json").write_text(json.dumps({"suite": manifest["suite"], "task": manifest["task"],
        "purpose": "Context capture only, expert outcomes copied from verified layout run",
        "records": records}, indent=2) + "\n")


if __name__ == "__main__":
    main()
