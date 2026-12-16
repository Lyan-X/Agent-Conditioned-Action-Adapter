"""Reconstruct and verify the visual-distractor scenes for policy analysis."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from libero_runtime import LiberoScene, candidates
from stage2_spatial import BOWLS, PLATE
from stage2_visual_distractor import DISTRACTOR, place


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    source = json.loads((a.source / "manifest.json").read_text())
    by_scene = {}
    for row in source["records"]:
        by_scene.setdefault(row["initial"], {})[row["descriptor"]] = row
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "images").mkdir()
    scene, rows = LiberoScene(source["task"]), []
    try:
        for trial in source["placements"]:
            initial, offset = trial["initial"], trial["offset"]
            if offset is None:
                continue
            if not place(scene, initial, offset):
                raise ValueError("Previously valid distractor placement failed")
            image, state = scene.observation()
            full_hash = hashlib.sha256(np.asarray(scene.image()).tobytes()).hexdigest()
            saved = by_scene[initial]
            if any(r["image_sha256"] != full_hash for r in saved.values()):
                raise ValueError("Reconstructed image differs from captured context")
            targets = candidates(scene)
            if any(saved[d]["target"] != t for d, t in targets.items()):
                raise ValueError("Target mapping changed")
            Image.fromarray(image).save(a.output / "images" / f"{initial:03}.png")
            rows.append({"initial": initial, "positions": [scene.position(n).tolist() for n in (*BOWLS, PLATE)],
                "state": state.tolist(), "layout_issue": None, "targets": targets,
                "distractor_position": scene.position(DISTRACTOR).tolist(),
                "expert": {d: {"outcome": saved[d]["outcome"]} for d in targets}})
    finally:
        scene.close()
    (a.output / "manifest.json").write_text(json.dumps({"task": source["task"],
        "variant": "visual_distractor", "object_order": [*BOWLS, PLATE], "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
