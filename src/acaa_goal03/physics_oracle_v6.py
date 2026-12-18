"""Sixth diagnostic revision, object feedback for transfer and placement on procedural CPU-only LIBERO scenes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from acaa_goal03.context_runtime import bddl_paths
from acaa_goal03.openvla_bridge import LIBERO_COMMIT, git_head

SEEDS = (3300311, 3300312, 3300313, 3300321, 3300322, 3300323)
PHASE_LIMITS = {"hover": 55, "descend": 45, "close": 25, "lift": 45,
                "transfer": 65, "lower": 45, "release": 25}


def position(core, name):
    return core.object_states_dict[name].get_geom_state()["pos"].copy()


def eef_position(core):
    return core.sim.data.get_site_xpos(core.robots[0].gripper.important_sites["grip_site"]).copy()


def episode(env, state, correct, other, np):
    env.seed(0)
    env.reset()
    env.set_init_state(state)
    for _ in range(10):
        _, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        if done:
            raise ValueError("Unexpected termination during stabilization")
    core = env.env
    target, destination = correct[1], correct[2]
    initial = position(core, target)
    plate = position(core, destination)
    phase, elapsed, step = "hover", 0, 0
    transitions, samples = [], []
    offset = None
    release_goal = None
    gripper = core.robots[0].gripper
    obj = core.get_object(target)
    left = gripper.important_geoms["left_fingerpad"][0]
    right = gripper.important_geoms["right_fingerpad"][0]
    model, data = core.sim.model, core.sim.data
    axis = (data.geom_xpos[model.geom_name2id(right)] - data.geom_xpos[model.geom_name2id(left)]).copy()
    axis[2] = 0
    norm = np.linalg.norm(axis)
    if norm < 1e-6:
        raise ValueError("Cannot resolve horizontal gripper axis")
    rim = .035 * axis / norm
    grasp_seen = False
    first_goal = None
    while step < sum(PHASE_LIMITS.values()):
        eef = eef_position(core)
        obj_pos = position(core, target)
        if phase == "hover":
            goal = initial + rim + np.array([0, 0, .15])
        elif phase == "descend":
            goal = initial + rim + np.array([0, 0, .035])
        elif phase == "close":
            goal = obj_pos + rim + np.array([0, 0, .035])
        elif phase == "lift":
            goal = eef + initial + np.array([0, 0, .18]) - obj_pos
        elif phase == "transfer":
            goal = eef + plate + np.array([0, 0, max(initial[2] - plate[2], 0) + .18]) - obj_pos
        elif phase == "lower":
            goal = eef + plate + np.array([0, 0, .070]) - obj_pos
        else:
            goal = release_goal
        distance = float(np.linalg.norm(goal - eef))
        move = np.clip((goal - eef) / .04, -1, 1)
        grip = -1 if phase in ("hover", "descend", "release") else 1
        action = [*map(float, move), 0, 0, 0, grip]
        _, _, done, _ = env.step(action)
        step += 1
        elapsed += 1
        grasp = bool(core._check_grasp(gripper, obj))
        grasp_seen |= grasp
        right = bool(core._eval_predicate(correct))
        wrong = bool(core._eval_predicate(other))
        if step % 10 == 0 or done or right or wrong:
            samples.append({"step": step, "phase": phase, "distance": distance,
                            "object_position": list(map(float, position(core, target))),
                            "eef_position": list(map(float, eef)), "goal": list(map(float, goal)),
                            "grasp_proxy": grasp, "correct_goal": right, "other_goal": wrong})
        if right and first_goal is None:
            first_goal = {"step": step, "phase": phase, "grasp": grasp}
        if wrong or (done and not right):
            return {"success": right and not wrong, "termination": "correct" if right and not wrong
                    else "wrong_or_done", "phase": phase, "steps": step, "grasp_seen": grasp_seen,
                    "transitions": transitions, "samples": samples}
        tolerance = .018 if phase in ("hover", "descend") else .012
        if phase == "transfer":
            tolerance = .030
        elif phase == "lower":
            tolerance = .020
        reached = distance < tolerance
        timed = elapsed >= PHASE_LIMITS[phase]
        advance = (phase == "close" and elapsed >= 25) or (phase == "release" and elapsed >= 25)
        if phase not in ("close", "release"):
            advance = reached
        if advance:
            transitions.append({"step": step, "phase": phase, "distance": distance, "grasp": grasp})
            if phase == "close":
                if not grasp:
                    return {"success": False, "termination": "no_grasp_at_close", "phase": phase,
                            "steps": step, "grasp_seen": grasp_seen, "transitions": transitions, "samples": samples}
                offset = position(core, target) - eef_position(core)
            if phase == "lower":
                release_goal = goal.copy()
            order = list(PHASE_LIMITS)
            if phase == "release":
                return {"success": bool(right and not wrong and not grasp),
                        "termination": "released_and_settled" if right and not grasp else "release_failed",
                        "phase": phase, "steps": step, "grasp_seen": grasp_seen,
                        "first_goal": first_goal, "transitions": transitions, "samples": samples}
            phase = order[order.index(phase) + 1]
            elapsed = 0
        elif timed:
            return {"success": False, "termination": "phase_timeout", "phase": phase,
                    "steps": step, "grasp_seen": grasp_seen, "transitions": transitions, "samples": samples}
    return {"success": False, "termination": "no_goal_after_release", "phase": phase,
            "steps": step, "grasp_seen": grasp_seen, "transitions": transitions, "samples": samples}


def main():
    p = argparse.ArgumentParser()
    for name in ("libero-source", "registry", "candidate-dir", "output", "config-dir"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    if git_head(a.libero_source) != LIBERO_COMMIT:
        raise ValueError("Unpinned LIBERO source")
    output, config = Path(a.output).resolve(), Path(a.config_dir).resolve()
    if output.exists() or config.exists():
        raise FileExistsError("Preserve existing diagnostic evidence")
    config.mkdir(parents=True, exist_ok=False)
    source = Path(a.libero_source).resolve() / "libero" / "libero"
    paths = {"benchmark_root": str(source), "bddl_files": str(source / "bddl_files"),
             "init_states": str(source / "init_files"), "assets": str(source / "assets"),
             "datasets": str(config / "unused_datasets")}
    (config / "config.yaml").write_text(json.dumps(paths), encoding="utf-8")
    os.environ["LIBERO_CONFIG_PATH"] = str(config)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["MUJOCO_GL"] = "disable"
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(a.libero_source).resolve()))
    import numpy as np
    from libero.libero.envs.env_wrapper import ControlEnv
    registry = json.loads(Path(a.registry).read_text(encoding="utf-8-sig"))
    paths, predicates = bddl_paths(registry, a.candidate_dir, 3)

    def create(path, seed):
        np.random.seed(seed)
        return ControlEnv(bddl_file_name=str(path), use_camera_obs=False,
                          has_offscreen_renderer=False, has_renderer=False)

    with output.open("x", encoding="utf-8") as out:
        def write(row):
            out.write(json.dumps(row, sort_keys=True) + "\n")
            out.flush()
        write({"type": "session", "scope": "privileged scripted CPU diagnostic",
               "task": 3, "seeds": SEEDS, "libero_commit": LIBERO_COMMIT,
               "official_initial_states_opened": False, "phase_limits": PHASE_LIMITS})
        for seed in SEEDS:
            env = create(paths[0], seed)
            try:
                env.seed(seed)
                env.reset()
                state = env.get_sim_state().copy()
            finally:
                env.close()
            digest = hashlib.sha256(state.tobytes()).hexdigest()
            for variant in (0, 1):
                start = time.perf_counter()
                row = {"type": "oracle_episode", "seed": seed, "variant": variant,
                       "initial_state_sha256": digest}
                env = create(paths[variant], seed)
                try:
                    result = episode(env, state, predicates[variant], predicates[1-variant], np)
                    row.update(result, status="completed")
                except Exception as exc:
                    row.update(status="error", success=False, error=repr(exc))
                finally:
                    env.close()
                row["seconds"] = time.perf_counter() - start
                write(row)


if __name__ == "__main__":
    main()
