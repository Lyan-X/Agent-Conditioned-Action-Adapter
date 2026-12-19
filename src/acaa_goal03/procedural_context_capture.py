"""Capture procedural candidate scenes for an exploratory, image-grounded S2 study."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from .context_runtime import bddl_paths
from .initial_relations import require_target_initial
from .oft_component_audit import upstream_function, verify_sources
from .openvla_bridge import LIBERO_COMMIT, git_head

ROOT = Path(__file__).resolve().parents[2]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_protocol(path):
    raw = Path(path).read_bytes()
    plan = json.loads(raw)
    for name, expected in plan["source_sha256_lf"].items():
        p = (ROOT / name).resolve()
        if ROOT not in p.parents or sha(p.read_text(encoding="utf-8-sig").encode()) != expected:
            raise ValueError("Changed registered source: " + name)
    return plan, sha(raw)


def main():
    p = argparse.ArgumentParser()
    for name in ("upstream", "libero", "candidate-dir", "registry", "protocol", "config-dir", "output-dir"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if not a.execute:
        p.error("Capture requires --execute")
    plan, protocol_hash = check_protocol(a.protocol)
    upstream, libero, config, output = (Path(x).resolve() for x in
                                       (a.upstream, a.libero, a.config_dir, a.output_dir))
    if git_head(libero) != LIBERO_COMMIT:
        raise ValueError("Unpinned LIBERO source")
    if config.exists() or output.exists() or config == output or config in output.parents or output in config.parents:
        raise FileExistsError("Fresh, distinct output and configuration paths required")
    if os.name == "nt" and any(p.drive.upper() != "D:" for p in (config, output)):
        raise ValueError("Windows outputs must be on D:")
    verify_sources(upstream, ("experiments/robot/libero/libero_utils.py",))
    registry = json.loads(Path(a.registry).read_text(encoding="utf-8-sig"))
    if registry["libero_commit"] != LIBERO_COMMIT:
        raise ValueError("Unpinned registry")
    paths = {t: bddl_paths(registry, a.candidate_dir, t) for t in plan["tasks"]}
    config.mkdir(parents=True)
    output.mkdir(parents=True)
    base = libero / "libero/libero"
    (config / "config.yaml").write_text(json.dumps({
        "benchmark_root": str(base), "bddl_files": str(base / "bddl_files"),
        "init_states": str(base / "init_files"), "assets": str(base / "assets"),
        "datasets": str(config / "unused_datasets")}), encoding="utf-8")
    os.environ.update(LIBERO_CONFIG_PATH=str(config), CUDA_VISIBLE_DEVICES="", MUJOCO_GL="glfw",
                      MPLCONFIGDIR=str(config / "mpl"), XDG_CACHE_HOME=str(config / "xdg"))
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(libero))
    import numpy as np
    from PIL import Image
    from libero.libero.envs import OffScreenRenderEnv
    scope = {}
    util = upstream / "experiments/robot/libero/libero_utils.py"
    full = upstream_function(util, "get_libero_image", scope)
    wrist = upstream_function(util, "get_libero_wrist_image", scope)
    dummy = upstream_function(util, "get_libero_dummy_action", scope)
    def make_env(path):
        return OffScreenRenderEnv(bddl_file_name=str(path), camera_heights=256, camera_widths=256)
    def image_info(array, name):
        image = np.ascontiguousarray(array)
        if image.shape != (256, 256, 3) or image.dtype != np.uint8:
            raise ValueError("Unexpected camera shape")
        with (output / name).open("xb") as f:
            Image.fromarray(image).save(f, format="PNG")
        return {"file": name, "sha256": sha((output / name).read_bytes()),
                "pixels_sha256": sha(image.tobytes())}
    records = []
    for task in plan["tasks"]:
        seed = plan["seed_base"] + task
        bddls, goals = paths[task]
        row = {"task": task, "seed": seed, "layout": "procedural_t%d_seed%d" % (task, seed),
               "variants": [], "pair_valid": False}
        records.append(row)
        try:
            np.random.seed(seed)
            env = make_env(bddls[0])
            try:
                env.seed(0)
                env.reset()
                state = env.get_sim_state().copy()
            finally:
                env.close()
            state_name = "state_%d.npy" % task
            with (output / state_name).open("xb") as f:
                np.save(f, state, allow_pickle=False)
            row["state"] = {"file": state_name, "sha256": sha((output / state_name).read_bytes()),
                            "array_sha256": sha(state.tobytes())}
            for variant, bddl in enumerate(bddls):
                np.random.seed(seed)
                env = make_env(bddl)
                try:
                    np.random.seed(seed)
                    env.seed(0)
                    env.reset()
                    obs = env.set_init_state(state)
                    restored = sha(env.get_sim_state().tobytes())
                    if restored != row["state"]["array_sha256"]:
                        raise ValueError("Initial state restore mismatch")
                    for _ in range(plan["wait_steps"]):
                        obs, _, done, _ = env.step(dummy("openvla"))
                        if done:
                            raise ValueError("Termination during stabilization")
                    if any(env.env._eval_predicate(g) for g in goals):
                        raise ValueError("A goal is initially satisfied")
                    relations = require_target_initial(env.env, goals)
                    full_img, wrist_img = full(obs), wrist(obs)
                    props = b"".join(np.asarray(obs[k]).tobytes() for k in
                        ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"))
                    hashes = {"restored_state": restored, "stabilized_state": sha(env.get_sim_state().tobytes()),
                        "model_body_pos": sha(env.env.sim.model.body_pos.tobytes()),
                        "full_pixels": sha(np.ascontiguousarray(full_img).tobytes()),
                        "wrist_pixels": sha(np.ascontiguousarray(wrist_img).tobytes()), "proprio": sha(props)}
                    vr = {"variant": variant, "hashes": hashes, "initial_relations": relations}
                    if variant == 0:
                        vr["full"] = image_info(full_img, "task_%d_full.png" % task)
                        vr["wrist"] = image_info(wrist_img, "task_%d_wrist.png" % task)
                    elif hashes != row["variants"][0]["hashes"]:
                        vr["full"] = image_info(full_img, "task_%d_v1_full.png" % task)
                        vr["wrist"] = image_info(wrist_img, "task_%d_v1_wrist.png" % task)
                    row["variants"].append(vr)
                finally:
                    env.close()
            row["pair_valid"] = len(row["variants"]) == 2 and row["variants"][0]["hashes"] == row["variants"][1]["hashes"]
        except Exception as exc:
            row["error_type"] = type(exc).__name__
            row["error"] = str(exc).replace(str(output), "<output>")
    manifest = {"scope": "procedural_development_only", "protocol_sha256": protocol_hash,
                "libero_commit": LIBERO_COMMIT, "records": records, "official_initial_states_opened": False}
    with (output / "manifest.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    print("Captured", len(records), "layouts; valid pairs", sum(r["pair_valid"] for r in records), flush=True)
    if not all(r["pair_valid"] for r in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
