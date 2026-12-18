"""Privileged side-push experiment using ordinary LIBERO robot actions."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from scipy.spatial.transform import Rotation

from acaa_goal03.openvla_bridge import LIBERO_COMMIT
from acaa_goal03.physics_skill_probe import create_env, setup, task_path
from acaa_goal03.physics_oracle_v4 import eef_position, position
from acaa_goal03.physics_skills_v3 import contacts, PUSH_GOAL

SEEDS = (3300411,)
LIMITS = {"orient": 55, "hover": 110, "descend": 100, "push": 160, "retreat": 45, "hold": 20}


def simulate(env, np):
    core = env.env
    for _ in range(10):
        _, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        if done:
            raise ValueError("Unexpected stabilization termination")
    controller = core.robots[0].controller
    desired_rotation = controller.ee_ori_mat.copy()
    orient_position = eef_position(core).copy()
    start = position(core, "plate_1")
    destination = core.sim.data.get_site_xpos("main_table_stove_front_region").copy()
    direction = destination - start
    direction[2] = 0
    direction /= np.linalg.norm(direction)
    lateral = np.array([direction[1], -direction[0], 0])
    offset = -direction * .05 + lateral * .03
    hover = start + offset + np.array([0, 0, .18])
    descend = start + offset + np.array([0, 0, .020])
    push = destination + offset
    push[2] = descend[2]
    phases = list(LIMITS)
    phase_i, elapsed, steps = 0, 0, 0
    samples, transitions = [], []
    any_goal, last_goal = False, False
    termination = "phase_limit"
    while phase_i < len(phases):
        phase = phases[phase_i]
        target = {"orient": orient_position, "hover": hover, "descend": descend, "push": push,
                  "retreat": retreat_target if phase == "retreat" else orient_position,
                  "hold": hold_target if phase == "hold" else orient_position}[phase]
        eef = eef_position(core)
        distance = float(np.linalg.norm(target - eef))
        rot_error = Rotation.from_matrix(desired_rotation @ controller.ee_ori_mat.T).as_rotvec()
        move = np.clip((target - eef) / .04, -1, 1)
        rotation = np.clip(rot_error / .5, -1, 1)
        _, _, done, _ = env.step([*map(float, move), *map(float, rotation), 1])
        steps += 1
        elapsed += 1
        last_goal = bool(core._eval_predicate(PUSH_GOAL))
        any_goal |= last_goal
        if steps % 5 == 0 or last_goal or done:
            samples.append({"step": steps, "phase": phase, "distance": distance,
                            "eef": eef_position(core).tolist(), "target": target.tolist(),
                            "plate": position(core, "plate_1").tolist(), "native_goal": last_goal,
                            "orientation_error": float(np.linalg.norm(rot_error)),
                            "robot_contacts": contacts(core)})
        if done:
            termination = "environment_done"
            break
        timed = elapsed >= LIMITS[phase]
        reached = distance < (.035 if phase == "hover" else .022)
        if phase == "orient":
            advance = reached and np.linalg.norm(rot_error) < .04
        elif phase == "hold":
            advance = timed
        else:
            advance = reached
        if advance:
            transitions.append({"step": steps, "phase": phase, "distance": distance,
                                "native_goal": last_goal})
            if phase == "push":
                retreat_target = eef_position(core) + np.array([0, 0, .10])
            if phase == "retreat":
                hold_target = eef_position(core).copy()
            phase_i += 1
            elapsed = 0
            if phase_i == len(phases):
                termination = "completed_phases"
                break
        elif timed:
            termination = "phase_timeout:" + phase
            break
    return {"success": last_goal, "ever_native_goal": any_goal, "termination": termination,
            "steps": steps, "initial_plate": start.tolist(),
            "final_plate": position(core, "plate_1").tolist(), "destination": destination.tolist(),
            "offset": offset.tolist(), "transitions": transitions, "samples": samples}


def main():
    p = argparse.ArgumentParser()
    for name in ("libero-source", "config-dir", "output"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    output = Path(a.output)
    if output.exists():
        raise FileExistsError(output)
    ControlEnv, np = setup(a.libero_source, a.config_dir)
    original = task_path(a.libero_source, 5).read_text(encoding="utf-8")
    old = "(0.04 -0.03 0.060000000000000005 -0.01)"
    if original.count(old) != 1:
        raise ValueError("Unexpected pinned plate initialization")
    derived = original.replace(old, "(0.04 0.11 0.06 0.13)", 1)
    derived_path = Path(a.config_dir).resolve() / "derived_push.bddl"
    with derived_path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(derived)
    derived_hash = hashlib.sha256(derived.encode("utf-8")).hexdigest()
    with output.open("x", encoding="utf-8", newline="\n") as out:
        def write(row):
            out.write(json.dumps(row, sort_keys=True) + "\n")
            out.flush()
        write({"type": "session", "controller": "side_push_v6", "seeds": SEEDS, "limits": LIMITS,
               "libero_commit": LIBERO_COMMIT, "official_initial_states_opened": False,
               "scope": "privileged procedural CPU feasibility with modified plate start",
               "derived_bddl_sha256_lf": derived_hash, "plate_region": [0.04, 0.11, 0.06, 0.13]})
        for seed in SEEDS:
            start = time.perf_counter()
            row = {"type": "episode", "skill": "push", "task": 5, "seed": seed}
            env = create_env(ControlEnv, np, derived_path, seed)
            try:
                row["initial_state_sha256"] = hashlib.sha256(env.get_sim_state().tobytes()).hexdigest()
                row.update(simulate(env, np), status="completed")
            except Exception as exc:
                row.update(status="error", success=False, error=repr(exc))
            finally:
                env.close()
            row["seconds"] = time.perf_counter() - start
            write(row)


if __name__ == "__main__":
    main()
