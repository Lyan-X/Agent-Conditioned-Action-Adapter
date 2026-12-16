"""Run spatial interventions with deterministic collision screening."""
import argparse
import json
from pathlib import Path

import numpy as np
import stage2_spatial as base

def physical_layout(positions):
    a, b, plate = positions
    if any(abs(p[0]) > 0.39 or abs(p[1]) > 0.39 for p in positions):
        return "outside_table_margin"
    if np.linalg.norm(a[:2] - b[:2]) < 0.07:
        return "bowl_overlap"
    if min(np.linalg.norm(p[:2] - plate[:2]) for p in (a, b)) < 0.075:
        return "plate_overlap"
    if any(abs(p[2] - 0.898) > 0.012 for p in (a, b)) or abs(plate[2] - 0.902) > 0.012:
        return "unstable_height"
    return None
metadata = {}
current = None

OFFSETS = {
    "translate": [(0.08, -0.10), (0.05, -0.08), (-0.05, -0.08), (0.06, 0.04), (-0.06, -0.04)],
    "bowl_shift": [(0.10, -0.10), (0.06, -0.10), (-0.08, -0.08), (0.08, 0.05), (-0.06, 0.05)],
}


def has_penetration(sim, names):
    prefixes = tuple(n + "_" for n in names)
    for contact in sim.data.contact[:sim.data.ncon]:
        a = sim.model.geom_id2name(contact.geom1) or ""
        b = sim.model.geom_id2name(contact.geom2) or ""
        if not (a.startswith(prefixes) or b.startswith(prefixes)):
            continue
        if a == "table_collision" or b == "table_collision":
            if contact.dist < -0.003:
                return True
        elif contact.dist < -0.0005:
            return True
    return False


def transform(scene, initial, variant):
    global current
    current = (variant, initial)
    scene.reset(initial)
    names = (*base.BOWLS, base.PLATE)
    original = np.stack([scene.position(n) for n in names])
    if variant == "original":
        metadata[current] = {"offset": None, "issue": None}
        return
    offsets = [(0, 0)] if variant == "identity_swap" else OFFSETS[variant]
    env = scene.env.env
    sim = env.sim
    joints = [env.objects_dict[n].joints[0] for n in names]
    for attempt, offset in enumerate(offsets):
        if attempt:
            scene.reset(initial)
            env = scene.env.env
            sim = env.sim
            joints = [env.objects_dict[n].joints[0] for n in names]
        qpos = [sim.data.get_joint_qpos(j).copy() for j in joints]
        if variant == "identity_swap":
            qpos[0][:2], qpos[1][:2] = qpos[1][:2].copy(), qpos[0][:2].copy()
            moved = base.BOWLS
        else:
            moved = names if variant == "translate" else base.BOWLS
            for q in qpos[:len(moved)]:
                q[:2] += offset
        for joint, q in zip(joints, qpos):
            sim.data.set_joint_qpos(joint, q)
            sim.data.set_joint_qvel(joint, np.zeros(6))
        sim.forward()
        if has_penetration(sim, moved):
            continue
        scene.obs = env._get_observations(force_update=True)
        for _ in range(10):
            scene.step(np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32))
        actual = np.stack([scene.position(n) for n in names])
        expected = original.copy()
        if variant == "identity_swap":
            expected[0, :2], expected[1, :2] = original[1, :2], original[0, :2]
        else:
            expected[:len(moved), :2] += offset
        stable = np.max(np.linalg.norm(actual - expected, axis=1)) < 0.015
        if stable and not physical_layout(actual):
            metadata[current] = {"offset": list(offset), "attempt": attempt + 1, "issue": None}
            return
    scene.reset(initial)
    metadata[current] = {"offset": None, "attempt": len(offsets), "issue": "no_feasible_layout"}


def layout(positions):
    issue = metadata.get(current, {}).get("issue")
    return issue or physical_layout(positions)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=int, required=True)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--last", type=int, required=True)
    p.add_argument("--variants", choices=base.VARIANTS, nargs="+", required=True)
    p.add_argument("--validate-expert", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    base.transform, base.valid_layout = transform, layout
    base.collect(a.task, a.first, a.last, a.variants, a.validate_expert, a.output)
    for variant in a.variants:
        path = a.output / variant / "manifest.json"
        data = json.loads(path.read_text())
        for row in data["rows"]:
            row["intervention"] = metadata[(variant, row["initial"])]
        path.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
