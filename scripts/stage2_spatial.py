"""Collect controlled scene layouts and calibrated visual labels in LIBERO."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from libero_runtime import LiberoScene, candidates, expert_rollout

BOWLS = ("akita_black_bowl_1", "akita_black_bowl_2")
PLATE = "plate_1"
VARIANTS = ("original", "identity_swap", "translate", "bowl_shift")


def project_pixels(points, matrix):
    homogeneous = np.concatenate((np.asarray(points), np.ones((len(points), 1))), axis=1)
    projected = homogeneous @ np.asarray(matrix).T
    col, row = projected[:, 0] / projected[:, 2], projected[:, 1] / projected[:, 2]
    # LIBERO observations are rotated 180 degrees, then resized from 128 to 64.
    return np.stack((63.25 - 0.5 * col, 0.5 * row - 0.25), axis=1)


def unproject_pixels(pixels, matrix, height):
    matrix = np.asarray(matrix)
    points = []
    for u, v in np.asarray(pixels):
        col, row = 126.5 - 2 * u, 2 * v + 0.5
        equations = np.stack((matrix[0] - col * matrix[2], matrix[1] - row * matrix[2]))
        xy = np.linalg.solve(equations[:, :2], -equations[:, 2] * height - equations[:, 3])
        points.append([*xy, height])
    return np.asarray(points)


def transform(scene, initial, variant):
    scene.reset(initial)
    if variant == "original":
        return
    env = scene.env.env
    joints = [env.objects_dict[n].joints[0] for n in (*BOWLS, PLATE)]
    qpos = [env.sim.data.get_joint_qpos(j).copy() for j in joints]
    if any(q.shape != (7,) for q in qpos):
        raise ValueError("Expected free joints")
    if variant == "identity_swap":
        qpos[0][:2], qpos[1][:2] = qpos[1][:2].copy(), qpos[0][:2].copy()
    elif variant == "translate":
        for q in qpos:
            q[:2] += [0.08, -0.10]
    elif variant == "bowl_shift":
        for q in qpos[:2]:
            q[:2] += [0.10, -0.10]
    else:
        raise ValueError(variant)
    for joint, q in zip(joints, qpos):
        env.sim.data.set_joint_qpos(joint, q)
    env.sim.forward()
    scene.obs = env._get_observations(force_update=True)
    for _ in range(10):
        scene.step(np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32))


def valid_layout(positions):
    a, b, plate = positions
    if any(abs(p[0]) > 0.35 or abs(p[1]) > 0.35 for p in positions):
        return "outside_table_margin"
    if np.linalg.norm(a[:2] - b[:2]) < 0.07:
        return "bowl_overlap"
    if min(np.linalg.norm(p[:2] - plate[:2]) for p in (a, b)) < 0.075:
        return "plate_overlap"
    return None


def collect(task, first, last, variants, validate, output):
    from robosuite.utils.camera_utils import get_camera_transform_matrix
    scene = LiberoScene(task)
    try:
        for variant in variants:
            folder = output / variant
            folder.mkdir(parents=True, exist_ok=False)
            (folder / "images").mkdir()
            rows = []
            for initial in range(first, last):
                transform(scene, initial, variant)
                positions = np.stack([scene.position(n) for n in (*BOWLS, PLATE)])
                matrix = get_camera_transform_matrix(scene.env.sim, "agentview", 128, 128)
                pixels = project_pixels(positions, matrix)
                image, state = scene.observation()
                Image.fromarray(image).save(folder / "images" / f"{initial:03}.png")
                issue = valid_layout(positions)
                row = {"initial": initial, "positions": positions.tolist(), "pixels": pixels.tolist(),
                       "state": state.tolist(), "layout_issue": issue, "matrix": matrix.tolist(),
                       "targets": candidates(scene), "expert": {}}
                if validate and not issue:
                    for descriptor, target in row["targets"].items():
                        transform(scene, initial, variant)
                        if not np.allclose(positions, [scene.position(n) for n in (*BOWLS, PLATE)], atol=1e-5):
                            raise ValueError("Non-deterministic transformed reset")
                        data, outcome = expert_rollout(scene, target)
                        row["expert"][descriptor] = {"outcome": outcome,
                            "first_action": data["actions"][0].tolist()}
                rows.append(row)
                print(variant, initial, issue or "valid", flush=True)
            result = {"suite": "libero_spatial", "task": task, "variant": variant,
                      "object_order": [*BOWLS, PLATE], "validated_expert": validate, "rows": rows}
            (folder / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    finally:
        scene.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=int, required=True)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--last", type=int, required=True)
    p.add_argument("--variants", choices=VARIANTS, nargs="+", required=True)
    p.add_argument("--validate-expert", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    collect(a.task, a.first, a.last, a.variants, a.validate_expert, a.output)


if __name__ == "__main__":
    main()
