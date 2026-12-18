"""Paired, privileged CPU feasibility for three physical skills.

This is a development diagnostic, not an evaluation of any learned policy.
Only ordinary robot actions are used after restoring the shared initial state.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

from scipy.spatial.transform import Rotation

from acaa_goal03.context_runtime import bddl_paths
from acaa_goal03.libero_cases import physical_hash, replace_section
from acaa_goal03.openvla_bridge import LIBERO_COMMIT
from acaa_goal03.physics_oracle_v6 import eef_position, episode, position
from acaa_goal03.physics_skill_probe import create_env, setup, task_path
from acaa_goal03.physics_skills_v3 import contacts

PILOT_SEED = 3300411
SKILLS = ("push",)
DRAWERS = (("middle", "g29"), ("top", "g18"))
PUSH_REGIONS = ("main_table_stove_front_region", "main_table_goal_alt_region")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def derived_pairs(source, config, registry, candidate_dir):
    source_paths, _ = bddl_paths(registry, candidate_dir, 3)
    pick_base = source_paths[0].read_text(encoding="utf-8")
    pick_base = pick_base.replace("(:regions", """(:regions
      (goal_drop_region (:target main_table) (:ranges ((-0.15 0.08 -0.07 0.16))))""", 1)
    pick_paths, pick_goals = [], []
    for i, (label, destination) in enumerate((("plate", "plate_1"),
                                              ("marked table region", "main_table_goal_drop_region"))):
        text = replace_section(pick_base, "language",
                               "(:language Place the black bowl on the cookie box on the " + label + ")")
        text = replace_section(text, "goal", "(:goal (And (On akita_black_bowl_1 " + destination + ")))")
        path = config / ("pick_" + str(i) + ".bddl")
        with path.open("x", encoding="utf-8", newline="\n") as out:
            out.write(text)
        pick_paths.append(path)
        pick_goals.append(["on", "akita_black_bowl_1", destination])
    original = task_path(source, 0).read_text(encoding="utf-8")
    drawer_paths, drawer_goals = [], []
    for level, _ in DRAWERS:
        region = "wooden_cabinet_1_" + level + "_region"
        text = replace_section(original, "language", "(:language Open the " + level + " drawer)")
        text = replace_section(text, "goal", "(:goal (And (Open " + region + ")))")
        path = config / ("drawer_" + level + ".bddl")
        with path.open("x", encoding="utf-8", newline="\n") as out:
            out.write(text)
        drawer_paths.append(path)
        drawer_goals.append(["open", region])
    original = task_path(source, 5).read_text(encoding="utf-8")
    old = "(0.04 -0.03 0.060000000000000005 -0.01)"
    if original.count(old) != 1:
        raise ValueError("Unexpected plate start")
    original = original.replace(old, "(0.04 0.11 0.06 0.13)", 1)
    original = original.replace("(:regions", """(:regions
      (goal_alt_region (:target main_table) (:ranges ((0.10 0.19 0.16 0.25))))""", 1)
    push_paths, push_goals = [], []
    for label, region in zip(("stove front", "alternate marked region"), PUSH_REGIONS):
        text = replace_section(original, "language", "(:language Push the plate to the " + label + ")")
        text = replace_section(text, "goal", "(:goal (And (On plate_1 " + region + ")))")
        path = config / ("push_" + str(len(push_paths)) + ".bddl")
        with path.open("x", encoding="utf-8", newline="\n") as out:
            out.write(text)
        push_paths.append(path)
        push_goals.append(["on", "plate_1", region])
    result = {"pick": (pick_paths, pick_goals), "drawer": (drawer_paths, drawer_goals),
              "push": (push_paths, push_goals)}
    for paths, _ in result.values():
        hashes = [physical_hash(p.read_text(encoding="utf-8")) for p in paths]
        if hashes[0] != hashes[1]:
            raise ValueError("Paired physical definitions differ")
    return result


def plate_contacts(core):
    model, data = core.sim.model, core.sim.data
    pairs = set()
    for i in range(data.ncon):
        c = data.contact[i]
        a = model.geom_id2name(c.geom1) or str(c.geom1)
        b = model.geom_id2name(c.geom2) or str(c.geom2)
        if "plate_1" in a or "plate_1" in b:
            pairs.add(tuple(sorted((a, b))))
    return sorted(pairs)


def controlled(env, skill, variant, goals, np):
    core = env.env
    for _ in range(10):
        _, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        if done:
            raise ValueError("Termination during stabilization")
    initial_goals = [bool(core._eval_predicate(g)) for g in goals]
    if any(initial_goals):
        raise ValueError("A paired goal already holds after stabilization")
    model, data = core.sim.model, core.sim.data
    controller = core.robots[0].controller
    reference = controller.ee_ori_mat.copy()
    orient_position = eef_position(core).copy()
    if skill == "drawer":
        level, geom = DRAWERS[variant]
        handle_id = model.geom_name2id("wooden_cabinet_1_" + geom)
        joint_id = model.joint_name2id("wooden_cabinet_1_" + level + "_level")
        qaddr = model.jnt_qposadr[joint_id]
        outward = -data.xaxis[joint_id].copy()
        handle_start = data.geom_xpos[handle_id].copy()
        qstart = float(data.qpos[qaddr])
        desired = Rotation.from_rotvec([-np.pi / 2, 0, 0]).as_matrix() @ reference
        limits = {"orient": 55, "hover": 75, "approach": 65, "close": 30, "pull": 110,
                  "release": 20, "retreat": 60, "hold": 20}
    else:
        start = position(core, "plate_1")
        destination = data.get_site_xpos(PUSH_REGIONS[variant]).copy()
        direction = destination - start
        direction[2] = 0
        direction /= np.linalg.norm(direction)
        offset = -direction * .045
        hover = start + offset + np.array([0, 0, .18])
        descend = start + offset + np.array([0, 0, .012])
        push = destination + offset + direction * .025
        push[2] = descend[2]
        desired = reference
        limits = {"orient": 55, "hover": 110, "descend": 140, "push": 600, "retreat": 45, "hold": 20}
    phases = list(limits)
    phase_i, elapsed, steps = 0, 0, 0
    samples, transitions = [], []
    last = [False, False]
    first_goal = None
    termination = "phase_limit"
    while phase_i < len(phases):
        phase = phases[phase_i]
        eef = eef_position(core)
        if skill == "drawer":
            handle = data.geom_xpos[handle_id].copy()
            if phase == "orient":
                target = orient_position
            elif phase == "hover":
                target = handle_start + outward * .16 + np.array([0, 0, .13])
            elif phase in ("approach", "close"):
                target = handle_start - outward * .003
            elif phase == "pull":
                target = handle + outward * .022 + np.array([0, .004, 0])
            elif phase == "release":
                target = release
            elif phase == "retreat":
                target = retreat
            else:
                target = hold
            grip = -1 if phase in ("orient", "hover", "approach", "release", "retreat", "hold") else 1
            speed = 1
        else:
            target = {"orient": orient_position, "hover": hover, "descend": descend,
                      "push": push, "retreat": retreat if phase == "retreat" else orient_position,
                      "hold": hold if phase == "hold" else orient_position}[phase]
            grip, speed = 1, .80 if phase in ("orient", "hover") else .20
        distance = float(np.linalg.norm(target - eef))
        rot_error = Rotation.from_matrix(desired @ controller.ee_ori_mat.T).as_rotvec()
        move = np.clip((target - eef) / .04, -speed, speed)
        rotation = np.clip(rot_error / .5, -1, 1)
        _, _, done, _ = env.step([*map(float, move), *map(float, rotation), grip])
        steps += 1
        elapsed += 1
        last = [bool(core._eval_predicate(g)) for g in goals]
        if steps % 5 == 0 or any(last) or done:
            sample = {"step": steps, "phase": phase, "eef": eef_position(core).tolist(),
                      "target": target.tolist(), "goals": last, "contacts": contacts(core)}
            if skill == "drawer":
                sample["qpos"] = float(data.qpos[qaddr])
            else:
                sample["plate"] = position(core, "plate_1").tolist()
                sample["plate_contacts"] = plate_contacts(core)
            samples.append(sample)
        if any(last) and first_goal is None:
            first_goal = {"step": steps, "phase": phase, "goals": last}
        if last[1-variant]:
            termination = "wrong_native_goal"
            break
        if first_goal and phase == "pull":
            release = eef_position(core).copy()
            transitions.append({"step": steps, "phase": phase, "native_goal": True})
            phase_i = phases.index("release")
            elapsed = 0
            continue
        if first_goal and phase == "push":
            retreat = eef_position(core) + np.array([0, 0, .10])
            transitions.append({"step": steps, "phase": phase, "native_goal": True})
            phase_i = phases.index("retreat")
            elapsed = 0
            continue
        if done and not any(last):
            termination = "environment_done"
            break
        timed = elapsed >= limits[phase]
        if phase == "orient":
            advance = distance < .02 and np.linalg.norm(rot_error) < .04
        elif phase in ("close", "release", "hold"):
            advance = timed
        elif phase == "pull":
            advance = False
        else:
            tol = .008 if skill == "push" and phase != "hover" else .035 if skill == "push" else .018
            advance = distance < tol
        if advance:
            transitions.append({"step": steps, "phase": phase})
            if phase == "release":
                retreat = eef_position(core) + outward * .08 + np.array([0, 0, .10])
            if phase == "push":
                retreat = eef_position(core) + np.array([0, 0, .10])
            if phase == "retreat":
                hold = eef_position(core).copy()
            phase_i += 1
            elapsed = 0
            if phase_i == len(phases):
                termination = "completed_phases"
        elif timed:
            termination = "phase_timeout:" + phase
            break
    result = {"success": last[variant] and not last[1-variant] and termination == "completed_phases",
              "first_goal": first_goal, "final_goals": last,
              "termination": termination, "steps": steps, "transitions": transitions, "samples": samples}
    if skill == "drawer":
        result.update(initial_qpos=qstart, final_qpos=float(data.qpos[qaddr]))
    else:
        result.update(initial_plate=start.tolist(), final_plate=position(core, "plate_1").tolist(),
                      destination=destination.tolist())
    return result


def main():
    p = argparse.ArgumentParser()
    for name in ("libero-source", "config-dir", "registry", "candidate-dir", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[PILOT_SEED])
    a = p.parse_args()
    output = Path(a.output)
    if output.exists() or len(set(a.seeds)) != len(a.seeds):
        raise ValueError("New output and unique seeds required")
    ControlEnv, np = setup(a.libero_source, a.config_dir)
    registry = json.loads(Path(a.registry).read_text(encoding="utf-8-sig"))
    pairs = derived_pairs(a.libero_source, Path(a.config_dir).resolve(), registry, a.candidate_dir)
    definitions = {skill: {"goals": goals, "sha256_lf": [digest(p.read_text(encoding="utf-8").encode())
                   for p in paths]} for skill, (paths, goals) in pairs.items()}
    with output.open("x", encoding="utf-8", newline="\n") as out:
        def write(row):
            out.write(json.dumps(row, sort_keys=True) + "\n")
            out.flush()
        write({"type": "session", "scope": "post hoc push development with relocated alternate region",
               "controller": "push_v6", "libero_commit": LIBERO_COMMIT, "seeds": a.seeds, "definitions": definitions,
               "official_initial_states_opened": False, "camera_rendering": False})
        for skill in SKILLS:
            paths, goals = pairs[skill]
            for seed in a.seeds:
                env = create_env(ControlEnv, np, paths[0], seed)
                try:
                    state = env.get_sim_state().copy()
                finally:
                    env.close()
                state_hash = digest(state.tobytes())
                for variant in (0, 1):
                    start, cpu = time.perf_counter(), time.process_time()
                    row = {"type": "episode", "skill": skill, "seed": seed, "variant": variant,
                           "initial_state_sha256": state_hash}
                    env = create_env(ControlEnv, np, paths[variant], seed)
                    try:
                        env.seed(0)
                        env.reset()
                        env.set_init_state(state)
                        actual = digest(env.get_sim_state().tobytes())
                        if actual != state_hash:
                            raise ValueError("Restored state differs from paired source")
                        if any(bool(env.env._eval_predicate(g)) for g in goals):
                            raise ValueError("A paired goal already holds before stabilization")
                        row["restored_state_sha256"] = actual
                        if skill == "pick":
                            result = episode(env, state, goals[variant], goals[1-variant], np)
                        else:
                            env.seed(0)
                            env.reset()
                            env.set_init_state(state)
                            result = controlled(env, skill, variant, goals, np)
                        row.update(result, status="completed")
                    except Exception as exc:
                        row.update(status="error", success=False, error=repr(exc))
                    finally:
                        env.close()
                    row.update(seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu)
                    write(row)


if __name__ == "__main__":
    main()
