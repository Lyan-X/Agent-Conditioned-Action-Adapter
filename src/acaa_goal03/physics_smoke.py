"""CPU-only procedural LIBERO physics smoke test. No official initial-state files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from acaa_goal03.context_runtime import bddl_paths
from acaa_goal03.openvla_bridge import LIBERO_COMMIT, git_head

SEEDS = (3300301, 3300302, 3300303)


def sample(env, names, predicates):
    core = env.env
    return {"positions": {name: [float(x) for x in core.object_states_dict[name].get_geom_state()["pos"]]
                          for name in names},
            "goals": [bool(core._eval_predicate(p)) for p in predicates],
            "eef": [float(x) for x in core.sim.data.get_site_xpos(core.robots[0].gripper.important_sites["grip_site"])]}


def settle(env):
    for _ in range(10):
        _, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        if done:
            raise ValueError("Environment terminated during no-op stabilization")


def main():
    p = argparse.ArgumentParser()
    for name in ("libero-source", "registry", "candidate-dir", "output", "config-dir"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    if git_head(a.libero_source) != LIBERO_COMMIT:
        raise ValueError("Unpinned LIBERO source")
    output, config = Path(a.output).resolve(), Path(a.config_dir).resolve()
    if output.exists() or config.exists():
        raise FileExistsError("Preserve existing smoke evidence and config")
    source = Path(a.libero_source).resolve() / "libero" / "libero"
    config.mkdir(parents=True, exist_ok=False)
    paths = {"benchmark_root": str(source), "bddl_files": str(source / "bddl_files"),
             "init_states": str(source / "init_files"), "assets": str(source / "assets"),
             "datasets": str(config / "unused_datasets")}
    (config / "config.yaml").write_text(json.dumps(paths), encoding="utf-8")
    os.environ["LIBERO_CONFIG_PATH"] = str(config)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(a.libero_source).resolve()))
    import numpy as np
    from libero.libero.envs.env_wrapper import ControlEnv
    registry = json.loads(Path(a.registry).read_text(encoding="utf-8-sig"))
    variants, predicates = bddl_paths(registry, a.candidate_dir, 3)
    names = [p[1] for p in predicates]
    with output.open("x", encoding="utf-8") as out:
        def write(row):
            out.write(json.dumps(row, sort_keys=True) + "\n")
            out.flush()
        write({"type": "session", "scope": "procedural CPU physics only", "task": 3,
               "libero_commit": LIBERO_COMMIT, "seeds": SEEDS, "camera_rendering": False,
               "official_initial_states_opened": False})
        for seed in SEEDS:
            start = time.perf_counter()
            row = {"type": "smoke", "seed": seed}
            try:
                np.random.seed(seed)
                env = ControlEnv(bddl_file_name=str(variants[0]), use_camera_obs=False,
                                 has_offscreen_renderer=False, has_renderer=False)
                try:
                    env.seed(seed)
                    env.reset()
                    state = env.get_sim_state().copy()
                    settle(env)
                    first = sample(env, names, predicates)
                finally:
                    env.close()
                np.random.seed(seed)
                env = ControlEnv(bddl_file_name=str(variants[1]), use_camera_obs=False,
                                 has_offscreen_renderer=False, has_renderer=False)
                try:
                    env.seed(seed)
                    env.reset()
                    env.set_init_state(state)
                    settle(env)
                    second = sample(env, names, predicates)
                finally:
                    env.close()
                same_positions = all(np.allclose(first["positions"][n], second["positions"][n],
                                                  atol=1e-6, rtol=0) for n in names)
                same_eef = bool(np.allclose(first["eef"], second["eef"], atol=1e-6, rtol=0))
                row.update(status="completed", initial_state_sha256=hashlib.sha256(state.tobytes()).hexdigest(),
                           first=first, second=second, positions_match=bool(same_positions),
                           eef_match=same_eef, goals_initially_false=not any(first["goals"] + second["goals"]))
            except Exception as exc:
                row.update(status="error", error=repr(exc))
            row["seconds"] = time.perf_counter() - start
            write(row)


if __name__ == "__main__":
    main()
