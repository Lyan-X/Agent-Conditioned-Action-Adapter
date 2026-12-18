"""Procedural CPU-only oracle matrix for development task templates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

from acaa_goal03.context_runtime import bddl_paths
from acaa_goal03.libero_cases import section
from acaa_goal03.openvla_bridge import LIBERO_COMMIT, git_head
from acaa_goal03.physics_oracle_v4 import episode

TASKS = (3, 5, 6, 7)
SEEDS = (3300331, 3300332)


def main():
    p = argparse.ArgumentParser()
    for name in ("libero-source", "registry", "candidate-dir", "output", "config-dir"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    if git_head(a.libero_source) != LIBERO_COMMIT:
        raise ValueError("Unpinned LIBERO source")
    output, config = Path(a.output).resolve(), Path(a.config_dir).resolve()
    if output.exists() or config.exists():
        raise FileExistsError("Preserve existing evidence")
    config.mkdir(parents=True, exist_ok=False)
    source = Path(a.libero_source).resolve() / "libero" / "libero"
    paths = {"benchmark_root": str(source), "bddl_files": str(source / "bddl_files"),
             "init_states": str(source / "init_files"), "assets": str(source / "assets"),
             "datasets": str(config / "unused_datasets")}
    (config / "config.yaml").write_text(json.dumps(paths), encoding="utf-8")
    os.environ.update(LIBERO_CONFIG_PATH=str(config), CUDA_VISIBLE_DEVICES="", MUJOCO_GL="disable")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(a.libero_source).resolve()))
    import numpy as np
    from libero.libero.envs.env_wrapper import ControlEnv
    registry = json.loads(Path(a.registry).read_text(encoding="utf-8-sig"))

    def create(path, seed):
        np.random.seed(seed)
        return ControlEnv(bddl_file_name=str(path), use_camera_obs=False,
                          has_offscreen_renderer=False, has_renderer=False)

    with output.open("x", encoding="utf-8") as out:
        def write(row):
            out.write(json.dumps(row, sort_keys=True) + "\n")
            out.flush()
        write({"type": "session", "scope": "procedural CPU privileged oracle",
               "tasks": TASKS, "seeds": SEEDS, "libero_commit": LIBERO_COMMIT,
               "official_initial_states_opened": False, "camera_rendering": False,
               "controller": "physics_oracle_v4"})
        for task in TASKS:
            variants, predicates = bddl_paths(registry, a.candidate_dir, task)
            initial = section(variants[0].read_text(encoding="utf-8"), "init")
            relations = {name: re.search(r"\(on\s+" + re.escape(name) + r"\s+([^()\s]+)\s*\)",
                                        initial, re.I).group(1) for name in [p[1] for p in predicates]}
            for seed in SEEDS:
                env = create(variants[0], seed)
                try:
                    env.seed(seed)
                    env.reset()
                    state = env.get_sim_state().copy()
                finally:
                    env.close()
                digest = hashlib.sha256(state.tobytes()).hexdigest()
                for variant in (0, 1):
                    start = time.perf_counter()
                    row = {"type": "oracle_episode", "task": task, "seed": seed,
                           "variant": variant, "initial_state_sha256": digest}
                    env = create(variants[variant], seed)
                    try:
                        env.seed(0)
                        env.reset()
                        env.set_init_state(state)
                        for _ in range(10):
                            _, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                            if done:
                                raise ValueError("Goal during stabilization")
                        row["initial_relations"] = {
                            name: bool(env.env._eval_predicate(["on", name, ref]))
                            for name, ref in relations.items()}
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
