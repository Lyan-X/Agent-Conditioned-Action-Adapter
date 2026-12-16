"""Collect physically checked, task-preserving visual distractor scenes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from libero_runtime import LiberoScene, candidates, expert_rollout
from stage2_spatial import BOWLS, PLATE
from stage2_spatial_v4 import has_penetration

DISTRACTOR = "glazed_rim_porcelain_ramekin_1"
OFFSETS = [(-0.08, -0.08), (0.08, -0.08), (-0.08, 0.04), (0.06, 0.06), (0, -0.12)]


def place(scene, initial, offset):
    scene.reset(initial)
    env = scene.env.env
    sim = env.sim
    joint = env.objects_dict[DISTRACTOR].joints[0]
    q = sim.data.get_joint_qpos(joint).copy()
    q[:2] += offset
    sim.data.set_joint_qpos(joint, q)
    sim.data.set_joint_qvel(joint, np.zeros(6))
    sim.forward()
    if has_penetration(sim, (DISTRACTOR,)):
        return False
    scene.obs = env._get_observations(force_update=True)
    for _ in range(10):
        scene.step(np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32))
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=int, required=True)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--last", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "scenes").mkdir()
    scene = LiberoScene(a.task)
    records, trials = [], []
    try:
        for initial in range(a.first, a.last):
            scene.reset(initial)
            original = np.stack([scene.position(n) for n in (*BOWLS, PLATE, DISTRACTOR)])
            chosen = None
            for offset in OFFSETS:
                if np.any(np.abs(original[3, :2] + offset) > 0.39) or not place(scene, initial, offset):
                    continue
                actual = np.stack([scene.position(n) for n in (*BOWLS, PLATE, DISTRACTOR)])
                expected = original.copy()
                expected[3, :2] += offset
                if np.max(np.linalg.norm(actual - expected, axis=1)) < 0.015:
                    chosen = offset
                    break
            trials.append({"initial": initial, "offset": list(chosen) if chosen else None})
            if chosen is None:
                print("rejected", initial, flush=True)
                continue
            image = scene.image()
            image.save(a.output / "scenes" / f"{initial:03}.png")
            image_hash = hashlib.sha256(np.asarray(image).tobytes()).hexdigest()
            mapping = candidates(scene)
            for descriptor, target in mapping.items():
                if not place(scene, initial, chosen):
                    raise ValueError("Non-deterministic distractor placement")
                if candidates(scene) != mapping:
                    raise ValueError("Target mapping changed")
                _, outcome = expert_rollout(scene, target)
                label = "near" if descriptor.startswith("closer") else "far"
                records.append({"initial": initial, "split": "test", "descriptor": descriptor,
                    "target": target, "image_sha256": image_hash, "demo": f"{initial:03}_{label}.npz",
                    "outcome": outcome})
            print("collected", initial, flush=True)
    finally:
        scene.close()
        (a.output / "manifest.json").write_text(json.dumps({"suite": "libero_spatial", "task": a.task,
            "purpose": "Context capture only, expert trajectories are not stored", "records": records,
            "placements": trials}, indent=2) + "\n")


if __name__ == "__main__":
    main()
