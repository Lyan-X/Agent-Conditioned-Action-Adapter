"""Audit native initial relations in previously observed procedural CPU states."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from acaa_goal03.context_runtime import bddl_paths
from acaa_goal03.initial_relations import audit_initial
from acaa_goal03.openvla_bridge import LIBERO_COMMIT, git_head
from acaa_goal03.physics_oracle_matrix import TASKS, SEEDS


def main():
    p = argparse.ArgumentParser()
    for name in ("libero-source", "registry", "candidate-dir", "reference", "output", "config-dir"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    if git_head(a.libero_source) != LIBERO_COMMIT:
        raise ValueError("Unpinned LIBERO source")
    output, config = Path(a.output).resolve(), Path(a.config_dir).resolve()
    if output.exists() or config.exists():
        raise FileExistsError("Preserve existing evidence")
    reference = [json.loads(l) for l in Path(a.reference).read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    hashes = {(r["task"], r["seed"], r["variant"]): r["initial_state_sha256"]
              for r in reference if r.get("type") == "oracle_episode"}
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

    def create(path, seed):
        np.random.seed(seed)
        return ControlEnv(bddl_file_name=str(path), use_camera_obs=False,
                          has_offscreen_renderer=False, has_renderer=False)

    with output.open("x", encoding="utf-8") as out:
        def write(row):
            out.write(json.dumps(row, sort_keys=True) + "\n")
            out.flush()
        write({"type": "session", "scope": "procedural initial relations only",
               "libero_commit": LIBERO_COMMIT, "tasks": TASKS, "seeds": SEEDS,
               "official_initial_states_opened": False, "camera_rendering": False})
        for task in TASKS:
            paths, _ = bddl_paths(registry, a.candidate_dir, task)
            for seed in SEEDS:
                env = create(paths[0], seed)
                try:
                    env.seed(seed)
                    env.reset()
                    state = env.get_sim_state().copy()
                finally:
                    env.close()
                digest = hashlib.sha256(state.tobytes()).hexdigest()
                for variant, path in enumerate(paths):
                    row = {"type": "initial_audit", "task": task, "seed": seed, "variant": variant,
                           "initial_state_sha256": digest,
                           "matches_reference": hashes.get((task, seed, variant)) == digest}
                    env = create(path, 0)
                    try:
                        env.seed(0)
                        env.reset()
                        env.set_init_state(state)
                        row["before"] = audit_initial(env.env)
                        for _ in range(10):
                            env.step([0, 0, 0, 0, 0, 0, -1])
                        row["after"] = audit_initial(env.env)
                        row["status"] = "completed"
                    except Exception as exc:
                        row["status"], row["error"] = "error", type(exc).__name__
                    finally:
                        env.close()
                    write(row)


if __name__ == "__main__":
    main()
