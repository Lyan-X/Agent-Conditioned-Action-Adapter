"""Test a wider waypoint tolerance on paired development route variants.

Only ordinary robot actions are sent after restoring each paired initial state.
This is a development feasibility study, not a learned-policy evaluation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

from .physics_oracle_v6 import eef_position, position
from .physics_skill_probe import create_env, setup
from .physics_cross_skill_v4 import derived_pairs

SEEDS = (3300451, 3300452, 3300453, 3300454)
HEIGHTS = (0.14, 0.22)
PHASE_LIMITS = {"hover": 55, "descend": 45, "close": 25, "lift": 45,
                "via": 65, "transfer": 65, "lower": 45, "release": 25}


def score_process(samples, band=None, box=None):
    carrying = [s for s in samples if s["grasp"]]
    transport = [s for s in carrying if s["phase"] in ("via", "transfer")]
    height_ok = band is None or (bool(transport) and all(band[0] <= s["eef"][2] <= band[1] for s in transport))
    route_ok = box is None or (bool(carrying) and all(
        not (box[0] <= s["eef"][0] <= box[1] and box[2] <= s["eef"][1] <= box[3]) for s in carrying))
    return {"height": bool(height_ok), "route": bool(route_ok),
            "transport_samples": len(transport), "carrying_samples": len(carrying)}


def episode(env, state, correct, other, family, variant, np):
    env.seed(0)
    env.reset()
    env.set_init_state(state)
    for _ in range(10):
        _, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        if done:
            raise ValueError("Unexpected stabilization termination")
    core = env.env
    if core._eval_predicate(correct) or core._eval_predicate(other):
        raise ValueError("A goal already holds")
    target, dest = correct[1], correct[2]
    initial, plate = position(core, target), position(core, dest)
    model, data = core.sim.model, core.sim.data
    gripper, obj = core.robots[0].gripper, core.get_object(target)
    left = gripper.important_geoms["left_fingerpad"][0]
    right = gripper.important_geoms["right_fingerpad"][0]
    axis = (data.geom_xpos[model.geom_name2id(right)] - data.geom_xpos[model.geom_name2id(left)]).copy()
    axis[2] = 0
    if np.linalg.norm(axis) < 1e-6:
        raise ValueError("Invalid gripper axis")
    rim = .035 * axis / np.linalg.norm(axis)
    height = HEIGHTS[variant] if family == "C7" else .18
    lift_z = max(initial[2], plate[2]) + height
    phases = [p for p in PHASE_LIMITS if p != "via" or family == "C8"]
    phase_i = elapsed = step = 0
    samples, transitions = [], []
    offset = band = box = via = release = None
    termination = "step_limit"
    right_goal = wrong_goal = grasp = False
    while phase_i < len(phases) and step < sum(PHASE_LIMITS.values()):
        phase = phases[phase_i]
        eef, obj_pos = eef_position(core), position(core, target)
        if phase == "hover":
            goal = initial + rim + np.array([0, 0, .15])
        elif phase == "descend":
            goal = initial + rim + np.array([0, 0, .035])
        elif phase == "close":
            goal = obj_pos + rim + np.array([0, 0, .035])
        elif phase == "lift":
            target_obj = initial.copy()
            target_obj[2] = lift_z
            goal = eef + target_obj - obj_pos
        elif phase == "via":
            goal = eef + via - obj_pos
        elif phase == "transfer":
            target_obj = plate.copy()
            target_obj[2] = lift_z
            goal = eef + target_obj - obj_pos
        elif phase == "lower":
            goal = eef + plate + np.array([0, 0, .070]) - obj_pos
        else:
            goal = release
        distance = float(np.linalg.norm(goal - eef))
        move = np.clip((goal - eef) / .04, -1, 1)
        grip = -1 if phase in ("hover", "descend", "release") else 1
        _, _, done, _ = env.step([*map(float, move), 0, 0, 0, grip])
        step += 1
        elapsed += 1
        grasp = bool(core._check_grasp(gripper, obj))
        right_goal, wrong_goal = bool(core._eval_predicate(correct)), bool(core._eval_predicate(other))
        samples.append({"step": step, "phase": phase, "eef": eef_position(core).tolist(),
                        "object": position(core, target).tolist(), "target_eef_before_step": goal.tolist(),
                        "eef_before_step": eef.tolist(), "distance_before_step": distance, "grasp": grasp,
                        "correct_goal": right_goal, "other_goal": wrong_goal})
        if wrong_goal or (done and not right_goal):
            termination = "wrong_goal_or_done"
            break
        if phase in ("close", "release"):
            advance = elapsed >= PHASE_LIMITS[phase]
        else:
            tol = .030 if phase in ("transfer", "via") else .020 if phase == "lower" else .012 if phase == "lift" else .018
            advance = distance < tol
        if advance:
            transitions.append({"step": step, "phase": phase, "distance": distance})
            if phase == "close":
                if not grasp:
                    termination = "no_grasp_at_close"
                    break
                offset = position(core, target) - eef_position(core)
                if family == "C7":
                    z = float(lift_z - offset[2])
                    band = (z - .025, z + .025)
                else:
                    delta = plate[:2] - initial[:2]
                    norm = np.linalg.norm(delta)
                    if norm < .05:
                        raise ValueError("Insufficient transfer distance")
                    normal = np.array([-delta[1], delta[0]]) / norm
                    midpoint = (initial + plate) / 2
                    midpoint[2] = lift_z
                    sign = 1 if variant == 0 else -1
                    center = midpoint[:2] - offset[:2] + sign * normal * .015
                    box = (float(center[0] - .025), float(center[0] + .025),
                           float(center[1] - .025), float(center[1] + .025))
                    via = midpoint.copy()
                    via[:2] -= sign * normal * .085
            if phase == "lower":
                release = goal.copy()
            if phase == "release":
                termination = "completed_phases"
                break
            phase_i += 1
            elapsed = 0
        elif elapsed >= PHASE_LIMITS[phase]:
            termination = "phase_timeout:" + phase
            break
    process = score_process(samples, band, box)
    success = (termination == "completed_phases" and right_goal and not wrong_goal and not grasp and
               (family != "C7" or band is not None) and (family != "C8" or box is not None) and
               process["height"] and process["route"])
    return {"success": bool(success), "native_success": bool(right_goal and not wrong_goal and not grasp),
            "termination": termination, "steps": step, "height_band": band, "avoid_xy": box,
            "process": process, "transitions": transitions, "samples": samples}


def verify_protocol(registry):
    root = Path(__file__).resolve().parents[2]
    protocol = json.loads((root / "research/goal03_language/PROCESS_CPU_V3_PROTOCOL.json").read_text(encoding="utf8"))
    def sha(path):
        return hashlib.sha256(Path(path).read_bytes().replace(bytes([13,10]), bytes([10]))).hexdigest()
    if protocol["seeds"] != list(SEEDS) or protocol["height_offsets"] != list(HEIGHTS):
        raise ValueError("Unexpected process protocol")
    for name, expected in protocol["source_sha256_lf"].items():
        if sha(root / name) != expected:
            raise ValueError("Changed source: " + name)
    if sha(registry) != protocol["registry_sha256_lf"]:
        raise ValueError("Changed candidate registry")
    return protocol


def main():
    p = argparse.ArgumentParser()
    for name in ("libero-source", "candidate-dir", "config-dir", "registry", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if not a.execute:
        p.error("A new CPU development run requires --execute")
    verify_protocol(a.registry)
    config, output = Path(a.config_dir).resolve(), Path(a.output).resolve()
    if config.exists() or output.exists():
        raise FileExistsError("Use fresh output and configuration paths")
    import os
    if os.name == "nt" and (config.drive.upper() != "D:" or output.drive.upper() != "D:"):
        raise ValueError("Windows outputs must remain on D:")
    ControlEnv, np = setup(a.libero_source, config)
    registry = json.loads(Path(a.registry).read_text(encoding="utf8"))
    pairs = derived_pairs(a.libero_source, config, registry, a.candidate_dir)
    paths, goals = pairs["pick"]
    with output.open("x", encoding="utf8", newline=chr(10)) as out:
        def write(row):
            out.write(json.dumps(row, sort_keys=True) + chr(10))
            out.flush()
        write({"type": "session", "scope": "privileged procedural CPU process feasibility",
               "seeds": SEEDS, "height_offsets": HEIGHTS, "official_initial_states_opened": False})
        for seed in SEEDS:
            env = create_env(ControlEnv, np, paths[0], seed)
            try:
                state = env.get_sim_state().copy()
            finally:
                env.close()
            state_hash = hashlib.sha256(state.tobytes()).hexdigest()
            for family in ("C8",):
                for variant in (0, 1):
                    start = time.perf_counter()
                    row = {"type": "episode", "seed": seed, "family": family, "variant": variant,
                           "initial_state_sha256": state_hash}
                    env = create_env(ControlEnv, np, paths[0], seed)
                    try:
                        env.seed(0)
                        env.reset()
                        env.set_init_state(state)
                        if hashlib.sha256(env.get_sim_state().tobytes()).hexdigest() != state_hash:
                            raise ValueError("Initial-state mismatch")
                        row.update(episode(env, state, goals[0], goals[1], family, variant, np), status="completed")
                    except Exception as exc:
                        row.update(status="error", success=False, error=repr(exc))
                    finally:
                        env.close()
                    row["seconds"] = time.perf_counter() - start
                    write(row)


if __name__ == "__main__":
    main()
