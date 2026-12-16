"""Collect fixed-split, paired privileged-expert LIBERO demonstrations."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from libero_runtime import LiberoScene, candidates, expert_rollout


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--split", choices=["train", "validation", "test"])
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--last", type=int, required=True, help="exclusive")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "scenes").mkdir()
    (args.output / "demos").mkdir()
    scene = LiberoScene(args.task)
    records = []
    try:
        for initial in range(args.first, args.last):
            scene.reset(initial)
            image = scene.image()
            image_bytes = np.asarray(image).tobytes()
            image_hash = hashlib.sha256(image_bytes).hexdigest()
            image.save(args.output / "scenes" / f"{initial:03}.png")
            targets = candidates(scene)
            split = args.split or ("train" if initial < 24 else "validation" if initial < 30 else "test")
            for descriptor, target in targets.items():
                scene.reset(initial)
                actual_hash = hashlib.sha256(np.asarray(scene.image()).tobytes()).hexdigest()
                if actual_hash != image_hash:
                    raise RuntimeError(f"Initial image mismatch at {initial}")
                if candidates(scene) != targets:
                    raise RuntimeError("Candidate mapping changed after reset")
                data, outcome = expert_rollout(scene, target)
                choice = "near" if descriptor.startswith("closer") else "far"
                filename = f"{initial:03}_{choice}.npz"
                np.savez_compressed(args.output / "demos" / filename, **data)
                records.append({"initial": initial, "split": split, "descriptor": descriptor,
                                "target": target, "image_sha256": image_hash,
                                "demo": filename, "outcome": outcome})
            print("collected", initial, flush=True)
    finally:
        scene.close()
        (args.output / "manifest.json").write_text(json.dumps({
            "suite": "libero_spatial", "task": args.task, "expert": "privileged simulator pose and Cartesian servo",
            "policy_observations": "RGB and 9D proprioception only", "records": records}, indent=2) + "\n")


if __name__ == "__main__":
    main()
