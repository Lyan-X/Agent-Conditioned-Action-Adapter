"""Inspect native drawer and push task geometry in CPU-only procedural LIBERO."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from acaa_goal03.openvla_bridge import LIBERO_COMMIT, git_head
from acaa_goal03.inventory import inventory

TASKS = (0, 5)
SEED = 3300411


def setup(libero_source, config_dir):
    if git_head(libero_source) != LIBERO_COMMIT:
        raise ValueError("Unpinned LIBERO source")
    config = Path(config_dir).resolve()
    config.mkdir(parents=True, exist_ok=False)
    source = Path(libero_source).resolve() / "libero" / "libero"
    (config / "config.yaml").write_text(json.dumps({
        "benchmark_root": str(source), "bddl_files": str(source / "bddl_files"),
        "init_states": str(source / "init_files"), "assets": str(source / "assets"),
        "datasets": str(config / "unused_datasets")}), encoding="utf-8")
    os.environ.update(LIBERO_CONFIG_PATH=str(config), CUDA_VISIBLE_DEVICES="", MUJOCO_GL="disable")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(libero_source).resolve()))
    from libero.libero.envs.env_wrapper import ControlEnv
    import numpy as np
    return ControlEnv, np


def task_path(source, task):
    row = next(r for r in inventory(source) if r["suite"] == "libero_goal" and r["task_id"] == task)
    return Path(source).resolve() / "libero" / "libero" / "bddl_files" / "libero_goal" / (row["name"] + ".bddl")


def create_env(ControlEnv, np, path, seed):
    np.random.seed(seed)
    env = ControlEnv(bddl_file_name=str(path), use_camera_obs=False,
                     has_offscreen_renderer=False, has_renderer=False)
    env.seed(seed)
    env.reset()
    return env


def inspect(core, np):
    model, data = core.sim.model, core.sim.data
    objects = {}
    for name in ("wooden_cabinet_1", "flat_stove_1", "plate_1"):
        if name in core.object_states_dict:
            objects[name] = np.asarray(core.object_states_dict[name].get_geom_state()["pos"]).tolist()
    joints = []
    for i in range(model.njnt):
        name = model.joint_id2name(i) or ""
        if "cabinet" in name or "stove" in name:
            joints.append({"name": name, "type": int(model.jnt_type[i]),
                "range": model.jnt_range[i].tolist(), "limited": bool(model.jnt_limited[i]),
                "qpos": float(data.qpos[model.jnt_qposadr[i]]),
                "axis_world": data.xaxis[i].tolist(), "anchor_world": data.xanchor[i].tolist()})
    sites, geoms = [], []
    for i in range(model.nsite):
        name = model.site_id2name(i) or ""
        if "cabinet" in name or "stove" in name:
            sites.append({"name": name, "position": data.site_xpos[i].tolist(),
                          "rotation": data.site_xmat[i].reshape(3, 3).tolist()})
    for i in range(model.ngeom):
        name = model.geom_id2name(i) or ""
        body = model.body_id2name(model.geom_bodyid[i]) or ""
        if ("cabinet" in name or "cabinet" in body) and any(
                s in (name + " " + body).lower() for s in ("handle", "drawer", "middle", "top", "bottom", "pull")):
            geoms.append({"name": name, "body": body, "position": data.geom_xpos[i].tolist(),
                          "size": model.geom_size[i].tolist(), "type": int(model.geom_type[i])})
    gripper = core.robots[0].gripper
    eef = data.get_site_xpos(gripper.important_sites["grip_site"]).tolist()
    return {"objects": objects, "joints": joints, "sites": sites, "geoms": geoms,
            "eef_position": eef, "goal": core.parsed_problem["goal_state"]}


def main():
    p = argparse.ArgumentParser()
    for name in ("libero-source", "config-dir", "output"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    output = Path(a.output)
    if output.exists():
        raise FileExistsError(output)
    ControlEnv, np = setup(a.libero_source, a.config_dir)
    with output.open("x", encoding="utf-8") as out:
        def write(row):
            out.write(json.dumps(row, sort_keys=True) + "\n")
            out.flush()
        write({"type": "session", "seed": SEED, "libero_commit": LIBERO_COMMIT,
               "scope": "procedural CPU geometry", "official_initial_states_opened": False})
        for task in TASKS:
            env = create_env(ControlEnv, np, task_path(a.libero_source, task), SEED)
            try:
                state = env.get_sim_state()
                for _ in range(10):
                    env.step([0, 0, 0, 0, 0, 0, -1])
                write({"type": "geometry", "task": task, "seed": SEED,
                       "state_sha256": hashlib.sha256(state.tobytes()).hexdigest(),
                       "geometry": inspect(env.env, np)})
            finally:
                env.close()


if __name__ == "__main__":
    main()
