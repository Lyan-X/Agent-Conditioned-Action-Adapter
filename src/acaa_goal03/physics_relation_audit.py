"""Diagnose the failed initial region predicate from the fixed CPU matrix."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from acaa_goal03.context_runtime import bddl_paths
from acaa_goal03.openvla_bridge import LIBERO_COMMIT, git_head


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
    config.mkdir(parents=True)
    source = Path(a.libero_source).resolve() / "libero" / "libero"
    (config / "config.yaml").write_text(json.dumps({
        "benchmark_root": str(source), "bddl_files": str(source / "bddl_files"),
        "init_states": str(source / "init_files"), "assets": str(source / "assets"),
        "datasets": str(config / "unused_datasets")}), encoding="utf-8")
    os.environ.update(LIBERO_CONFIG_PATH=str(config), CUDA_VISIBLE_DEVICES="", MUJOCO_GL="disable")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(a.libero_source).resolve()))
    import numpy as np
    from libero.libero.envs.env_wrapper import ControlEnv
    registry = json.loads(Path(a.registry).read_text(encoding="utf-8-sig"))
    variants, _ = bddl_paths(registry, a.candidate_dir, 6)
    np.random.seed(3300331)
    env = ControlEnv(bddl_file_name=str(variants[0]), use_camera_obs=False,
                     has_offscreen_renderer=False, has_renderer=False)
    try:
        env.seed(3300331)
        env.reset()
        state = env.get_sim_state().copy()
        env.seed(0)
        env.reset()
        env.set_init_state(state)
        for _ in range(10):
            env.step([0, 0, 0, 0, 0, 0, -1])
        core = env.env
        obj, region = "akita_black_bowl_1", "main_table_next_to_box_region"
        pos = core.object_states_dict[obj].get_geom_state()["pos"]
        site = core.object_sites_dict[region]
        site_pos = core.sim.data.get_site_xpos(region)
        site_mat = core.sim.data.get_site_xmat(region)
        parent = core.object_states_dict[region].parent_name
        cookie = core.object_states_dict["cookies_1"].get_geom_state()["pos"]
        result = {"task": 6, "seed": 3300331, "scope": "procedural region diagnostic",
                  "initial_state_sha256": hashlib.sha256(state.tobytes()).hexdigest(),
                  "object_position": list(map(float, pos)), "region_position": list(map(float, site_pos)),
                  "cookie_position": list(map(float, cookie)),
                  "region_under": bool(site.under(site_pos, site_mat, pos)),
                  "parent_contact": (bool(core.check_contact(core.get_object(parent), core.get_object(obj))) if core.get_object(parent) is not None else None),
                  "native_on": bool(core._eval_predicate(["on", obj, region])),
                  "xy_distance_to_cookie": float(np.linalg.norm(pos[:2] - cookie[:2]))}
    finally:
        env.close()
    with output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
