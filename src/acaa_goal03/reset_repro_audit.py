"""Audit paired procedural LIBERO resets without loading a policy or official states."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from .context_runtime import bddl_paths
from .oft_component_audit import upstream_function, verify_sources
from .openvla_bridge import LIBERO_COMMIT, git_head

FIELDS = ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos",
          "robot0_eef_quat", "robot0_gripper_qpos")


def array_hash(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    for name in ("upstream", "libero", "candidate-dir", "registry", "protocol", "work-dir", "output"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    upstream, libero, work, output = (Path(x).resolve() for x in
                                     (a.upstream, a.libero, a.work_dir, a.output))
    if work.exists() or output.exists():
        raise FileExistsError("Use fresh work and output paths")
    protocol_bytes = Path(a.protocol).read_bytes()
    protocol = json.loads(protocol_bytes)
    expected = {"scope": "procedural_reset_audit", "tasks": [3, 5, 6],
                "seed": 3300601, "repeats": 2, "wait_steps": 10,
                "modes": ["current", "seed_before_construct_and_reset"]}
    if protocol != expected:
        raise ValueError("Unexpected protocol")
    if git_head(libero) != LIBERO_COMMIT:
        raise ValueError("Unpinned LIBERO source")
    source_hashes = verify_sources(upstream, ("experiments/robot/libero/libero_utils.py",))
    registry = json.loads(Path(a.registry).read_text(encoding="utf-8-sig"))
    if registry["libero_commit"] != LIBERO_COMMIT:
        raise ValueError("Unpinned registry")
    variants = {t: bddl_paths(registry, a.candidate_dir, t) for t in protocol["tasks"]}
    work.mkdir(parents=True)
    config = work / "libero"
    config.mkdir()
    base = libero / "libero/libero"
    (config / "config.yaml").write_text(json.dumps({
        "benchmark_root": str(base), "bddl_files": str(base / "bddl_files"),
        "init_states": str(base / "init_files"), "assets": str(base / "assets"),
        "datasets": str(work / "unused_datasets")}), encoding="utf-8")
    os.environ.update(LIBERO_CONFIG_PATH=str(config), MUJOCO_GL="glfw",
                      CUDA_VISIBLE_DEVICES="", MPLCONFIGDIR=str(work / "mpl"),
                      XDG_CACHE_HOME=str(work / "xdg"))
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(libero))
    import numpy as np
    from libero.libero.envs import OffScreenRenderEnv
    scope = {}
    dummy = upstream_function(upstream / "experiments/robot/libero/libero_utils.py",
                              "get_libero_dummy_action", scope)
    def make_env(path):
        return OffScreenRenderEnv(bddl_file_name=str(path), camera_heights=256, camera_widths=256)
    def capture(env, state, predicates):
        env.seed(0)
        env.reset()
        obs = env.set_init_state(state)
        for _ in range(protocol["wait_steps"]):
            obs, _, done, _ = env.step(dummy("openvla"))
            if done:
                raise ValueError("Terminated during stabilization")
        return {"observation": {k: array_hash(obs[k]) for k in FIELDS},
                "sim_state": array_hash(env.get_sim_state()),
                "model_body_pos": array_hash(env.env.sim.model.body_pos),
                "goals": [bool(env.env._eval_predicate(x)) for x in predicates]}

    rows, groups = [], []
    start = time.perf_counter()
    for task in protocol["tasks"]:
        paths, predicates = variants[task]
        seed = protocol["seed"] + task
        np.random.seed(seed)
        env = make_env(paths[0])
        try:
            env.seed(0)
            env.reset()
            state = env.get_sim_state().copy()
        finally:
            env.close()
        for mode in protocol["modes"]:
            np.random.seed(seed)
            group = []
            for repeat in range(protocol["repeats"]):
                for variant, path in enumerate(paths):
                    if mode == "seed_before_construct_and_reset":
                        np.random.seed(seed)
                    env = make_env(path)
                    try:
                        if mode == "seed_before_construct_and_reset":
                            np.random.seed(seed)
                        record = capture(env, state, predicates)
                    finally:
                        env.close()
                    record.update(task=task, mode=mode, repeat=repeat, variant=variant)
                    rows.append(record)
                    group.append(record)
            groups.append({"task": task, "mode": mode, "count": len(group),
                "same_observation": len({json.dumps(r["observation"], sort_keys=True) for r in group}) == 1,
                "same_sim_state": len({r["sim_state"] for r in group}) == 1,
                "same_model_body_pos": len({r["model_body_pos"] for r in group}) == 1,
                "all_goals_initially_false": all(not any(r["goals"]) for r in group)})
    result = {"scope": protocol["scope"], "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
              "source_sha256": source_hashes, "groups": groups, "records": rows,
              "official_initial_states_opened": False, "model_loaded": False,
              "seconds": time.perf_counter() - start}
    with output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print("Reset audit complete", json.dumps(groups), flush=True)


if __name__ == "__main__":
    main()
