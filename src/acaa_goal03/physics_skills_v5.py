"""Privileged CPU control probes for LIBERO-Goal drawer and push skills."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from scipy.spatial.transform import Rotation

from acaa_goal03.physics_skill_probe import create_env, setup, task_path
from acaa_goal03.physics_oracle_v4 import eef_position, position
from acaa_goal03.openvla_bridge import LIBERO_COMMIT

DRAWER_GOAL = ["open", "wooden_cabinet_1_middle_region"]
PUSH_GOAL = ["on", "plate_1", "main_table_stove_front_region"]
SEEDS = (3300411,)
LIMITS = {"drawer": {"orient": 55, "hover": 75, "approach": 65, "close": 30, "pull": 110, "hold": 20},
          "push": {"hover": 75, "descend": 60, "push": 140, "retreat": 40, "hold": 20}}


def contacts(core):
    model, data = core.sim.model, core.sim.data
    pairs = set()
    for i in range(data.ncon):
        c = data.contact[i]
        a = model.geom_id2name(c.geom1) or str(c.geom1)
        b = model.geom_id2name(c.geom2) or str(c.geom2)
        body_a = model.body_id2name(model.geom_bodyid[c.geom1]) or ""
        body_b = model.body_id2name(model.geom_bodyid[c.geom2]) or ""
        if any(x in (a + b + body_a + body_b).lower() for x in ("robot", "gripper", "panda")):
            pairs.add(tuple(sorted((a + ":" + body_a, b + ":" + body_b))))
    return sorted(pairs)


def simulate(env, skill, np):
    core = env.env
    for _ in range(10):
        _, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        if done:
            raise ValueError("Unexpected stabilization termination")
    model, data = core.sim.model, core.sim.data
    gripper = core.robots[0].gripper
    if skill == "drawer":
        handle_id = model.geom_name2id("wooden_cabinet_1_g29")
        joint_id = model.joint_name2id("wooden_cabinet_1_middle_level")
        qaddr = model.jnt_qposadr[joint_id]
        outward = -data.xaxis[joint_id].copy()
        handle_start = data.geom_xpos[handle_id].copy()
        initial = float(data.qpos[qaddr])
        start = handle_start.copy()
        controller = core.robots[0].controller
        reference = controller.ee_ori_mat.copy()
        desired_rotation = Rotation.from_rotvec([-np.pi / 2, 0, 0]).as_matrix() @ reference
        orient_position = eef_position(core).copy()
        goal_pred = DRAWER_GOAL
    else:
        start = position(core, "plate_1")
        destination = data.get_site_xpos("main_table_stove_front_region").copy()
        direction = destination - start
        direction[2] = 0
        direction /= np.linalg.norm(direction)
        goal_pred = PUSH_GOAL
    phases = list(LIMITS[skill])
    phase_i, elapsed, steps = 0, 0, 0
    samples, transitions = [], []
    any_goal, last_goal, done = False, False, False
    termination = "phase_limit"
    while phase_i < len(phases):
        phase = phases[phase_i]
        eef = eef_position(core)
        if skill == "drawer":
            handle = data.geom_xpos[handle_id].copy()
            qpos = float(data.qpos[qaddr])
            if phase == "orient":
                target = orient_position
            elif phase == "hover":
                target = handle_start + outward * .16 + np.array([0, 0, .13])
            elif phase in ("approach", "close"):
                target = handle_start - outward * .003
            elif phase == "pull":
                target = handle + outward * .022 + np.array([0, .004, .0])
            else:
                target = eef.copy() if elapsed == 0 else hold_target
            grip = -1 if phase in ("orient", "hover", "approach") else 1
        else:
            obj = position(core, "plate_1")
            if phase == "hover":
                target = start - direction * .09 + np.array([0, 0, .18])
            elif phase == "descend":
                target = start - direction * .065 + np.array([0, 0, .014])
            elif phase == "push":
                target = destination - direction * .048
                target[2] = start[2] + .012
            elif phase == "retreat":
                target = retreat_target
            else:
                target = hold_target
            grip = 1
        distance = float(np.linalg.norm(target - eef))
        move = np.clip((target - eef) / .04, -1, 1)
        rotation = np.zeros(3)
        if skill == "drawer":
            rot_error = Rotation.from_matrix(desired_rotation @ controller.ee_ori_mat.T).as_rotvec()
            rotation = np.clip(rot_error / .5, -1, 1)
        _, _, done, _ = env.step([*map(float, move), *map(float, rotation), grip])
        steps += 1
        elapsed += 1
        last_goal = bool(core._eval_predicate(goal_pred))
        any_goal |= last_goal
        if steps % 5 == 0 or last_goal or done:
            row = {"step": steps, "phase": phase, "distance": distance,
                   "eef": eef_position(core).tolist(), "target": target.tolist(),
                   "native_goal": last_goal, "robot_contacts": contacts(core)}
            if skill == "drawer":
                pads = [gripper.important_geoms[k][0] for k in ("left_fingerpad", "right_fingerpad")]
                row.update(pad_positions=[data.geom_xpos[model.geom_name2id(k)].tolist() for k in pads],
                           orientation_error=float(np.linalg.norm(rot_error)),
                           qpos=float(data.qpos[qaddr]), handle=data.geom_xpos[handle_id].tolist(),
                           other_open=[bool(core._eval_predicate(["open", "wooden_cabinet_1_" + x + "_region"]))
                                       for x in ("top", "bottom")])
            else:
                row.update(plate=position(core, "plate_1").tolist())
            samples.append(row)
        if done:
            termination = "environment_done"
            break
        timed = elapsed >= LIMITS[skill][phase]
        reached = distance < (.035 if skill == "push" and phase == "hover" else
                              .018 if phase in ("hover", "approach", "descend") else .024)
        if phase == "orient":
            advance = distance < .02 and np.linalg.norm(rot_error) < .04
        elif phase in ("close", "hold"):
            advance = timed
        elif phase == "pull":
            advance = last_goal
        elif phase == "push":
            advance = reached
        else:
            advance = reached
        if advance:
            transitions.append({"step": steps, "phase": phase, "native_goal": last_goal,
                                "distance": distance})
            if phase == "pull":
                hold_target = eef_position(core).copy()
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
    result = {"success": last_goal, "ever_native_goal": any_goal, "termination": termination,
              "steps": steps, "transitions": transitions, "samples": samples}
    if skill == "drawer":
        result.update(initial_qpos=initial, final_qpos=float(data.qpos[qaddr]))
    else:
        result.update(initial_plate=start.tolist(), final_plate=position(core, "plate_1").tolist(),
                      destination=destination.tolist())
    return result


def main():
    p = argparse.ArgumentParser()
    for name in ("libero-source", "config-dir", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--skill", choices=("drawer", "push", "both"), default="both")
    a = p.parse_args()
    output = Path(a.output)
    if output.exists():
        raise FileExistsError(output)
    ControlEnv, np = setup(a.libero_source, a.config_dir)
    with output.open("x", encoding="utf-8", newline="\n") as out:
        def write(row):
            out.write(json.dumps(row, sort_keys=True) + "\n")
            out.flush()
        write({"type": "session", "controller": "skill_v5", "seeds": SEEDS, "limits": LIMITS,
               "libero_commit": LIBERO_COMMIT, "official_initial_states_opened": False,
               "scope": "privileged procedural CPU feasibility"})
        for seed in SEEDS:
            for skill, task in (("drawer", 0), ("push", 5)):
                if a.skill != "both" and a.skill != skill:
                    continue
                start = time.perf_counter()
                row = {"type": "episode", "skill": skill, "task": task, "seed": seed}
                env = create_env(ControlEnv, np, task_path(a.libero_source, task), seed)
                try:
                    row["initial_state_sha256"] = hashlib.sha256(env.get_sim_state().tobytes()).hexdigest()
                    row.update(simulate(env, skill, np), status="completed")
                except Exception as exc:
                    row.update(status="error", success=False, error=repr(exc))
                finally:
                    env.close()
                row["seconds"] = time.perf_counter() - start
                write(row)


if __name__ == "__main__":
    main()
