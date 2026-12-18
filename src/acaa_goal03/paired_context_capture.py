"""Capture and audit paired procedural images and states on local D:."""
import argparse
import json
import os
from pathlib import Path
import sys

from acaa_goal03.openvla_bridge import LIBERO_COMMIT, git_head
from acaa_goal03.paired_context_common import SEEDS, SKILLS, context_fixture, load_protocol, sha

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser()
    for name in ("libero-source", "candidate-dir", "config-dir", "output-dir"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if not a.execute:
        p.error("Capture requires --execute")
    load_protocol(ROOT)
    source = Path(a.libero_source).resolve()
    config, output = Path(a.config_dir).resolve(), Path(a.output_dir).resolve()
    if os.name == "nt" and any(x.drive.upper() != "D:" for x in (config, output)):
        raise ValueError("Windows outputs must be on D:")
    if git_head(source) != LIBERO_COMMIT:
        raise ValueError("Unpinned LIBERO source")
    if config.exists() or output.exists() or config == output or config in output.parents or output in config.parents:
        raise FileExistsError("Fresh distinct output and configuration directories required")
    config.mkdir(parents=True)
    output.mkdir(parents=True)
    base = source / "libero" / "libero"
    (config / "config.yaml").write_text(json.dumps({
        "benchmark_root": str(base), "bddl_files": str(base / "bddl_files"),
        "init_states": str(base / "init_files"), "assets": str(base / "assets"),
        "datasets": str(config / "unused_datasets")}), encoding="utf-8")
    os.environ.update(LIBERO_CONFIG_PATH=str(config), CUDA_VISIBLE_DEVICES="",
                      MUJOCO_GL="glfw", PYTHONDONTWRITEBYTECODE="1")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source))
    import numpy as np
    from PIL import Image
    from libero.libero.envs import OffScreenRenderEnv
    from acaa_goal03.physics_cross_skill_v4 import derived_pairs
    from acaa_goal03.libero_cases import physical_hash
    registry = json.loads((ROOT / "research/goal03_language/candidate_registry.json").read_text(encoding="utf-8-sig"))
    pairs = derived_pairs(source, config, registry, a.candidate_dir)
    rows = []
    with (output / "capture.jsonl").open("x", encoding="utf-8", newline="\n") as out:
        def write(row):
            out.write(json.dumps(row, sort_keys=True) + "\n")
            out.flush()
        write({"type": "session", "libero_commit": LIBERO_COMMIT, "seeds": SEEDS,
               "scope": "procedural development, no official initialization or learned policy"})
        for skill in SKILLS:
            paths, goals = pairs[skill]
            definitions = [p.read_text(encoding="utf-8") for p in paths]
            physical = [physical_hash(text) for text in definitions]
            if physical[0] != physical[1] or goals[0] == goals[1]:
                raise ValueError("Invalid physical pair definition")
            for seed in SEEDS:
                row = {"type": "pair", "skill": skill, "seed": seed, "variants": [],
                       "physical_definition_sha256": physical[0],
                       "bddl_sha256_lf": [sha(t.encode()) for t in definitions]}
                state = None
                for variant in (0, 1):
                    env = None
                    try:
                        np.random.seed(seed)
                        env = OffScreenRenderEnv(bddl_file_name=str(paths[variant]),
                            camera_names=["agentview"], camera_heights=256, camera_widths=256)
                        env.seed(seed)
                        env.reset()
                        if state is None:
                            state = env.get_sim_state().copy()
                            state_file = skill + "_" + str(seed) + ".npy"
                            with (output / state_file).open("xb") as f:
                                np.save(f, state, allow_pickle=False)
                            row.update(state_file=state_file, state_sha256=sha(state.tobytes()))
                        env.seed(0)
                        env.reset()
                        env.set_init_state(state)
                        restored = sha(env.get_sim_state().tobytes())
                        if restored != sha(state.tobytes()):
                            raise ValueError("Restored state mismatch")
                        for _ in range(10):
                            obs, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                            if done:
                                raise ValueError("Termination during stabilization")
                        rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
                        if rgb.shape != (256, 256, 3) or rgb.dtype != np.uint8:
                            raise ValueError("Unexpected image")
                        proprio = b"".join(np.asarray(obs[k]).tobytes() for k in
                            ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"))
                        goals_now = [bool(env.env._eval_predicate(g)) for g in goals]
                        if any(goals_now):
                            raise ValueError("A goal holds before execution")
                        name = skill + "_" + str(seed) + "_v" + str(variant) + ".png"
                        with (output / name).open("xb") as f:
                            Image.fromarray(rgb).save(f, format="PNG")
                        row["variants"].append({"variant": variant, "status": "captured",
                            "restored_state_sha256": restored,
                            "stabilized_state_sha256": sha(env.get_sim_state().tobytes()),
                            "rgb_sha256": sha(rgb.tobytes()), "image_file": name,
                            "image_sha256": sha((output / name).read_bytes()),
                            "proprio_sha256": sha(proprio), "initial_goals": goals_now})
                    except Exception as exc:
                        row["variants"].append({"variant": variant, "status": "error",
                                                 "error_type": type(exc).__name__, "error": str(exc)})
                    finally:
                        if env is not None:
                            env.close()
                keys = ("restored_state_sha256", "stabilized_state_sha256", "rgb_sha256", "proprio_sha256")
                row["pair_valid"] = (all(v["status"] == "captured" for v in row["variants"])
                                     and all(row["variants"][0][k] == row["variants"][1][k] for k in keys))
                for family in ("C1", "C3", "C5"):
                    for variant in (0, 1):
                        context_fixture(skill, family, variant, seed)
                write(row)


if __name__ == "__main__":
    main()
