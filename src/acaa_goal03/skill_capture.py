"""Capture procedural LIBERO views for a separate, non-official S2 diagnostic."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from acaa_goal03.openvla_bridge import LIBERO_COMMIT, git_head


SEED = 3300451


def main():
    p = argparse.ArgumentParser()
    for name in ("libero-source", "candidate-dir", "registry", "config-dir", "output-dir"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    source = Path(a.libero_source).resolve()
    config, output = Path(a.config_dir).resolve(), Path(a.output_dir).resolve()
    if git_head(source) != LIBERO_COMMIT:
        raise ValueError("Unpinned LIBERO source")
    if config.exists() or output.exists() or config == output:
        raise ValueError("New, distinct configuration and output directories required")
    config.mkdir(parents=True)
    output.mkdir(parents=True)
    root = source / "libero" / "libero"
    (config / "config.yaml").write_text(json.dumps({
        "benchmark_root": str(root), "bddl_files": str(root / "bddl_files"),
        "init_states": str(root / "init_files"), "assets": str(root / "assets"),
        "datasets": str(config / "unused_datasets")}), encoding="utf-8")
    os.environ.update(LIBERO_CONFIG_PATH=str(config), CUDA_VISIBLE_DEVICES="", MUJOCO_GL="glfw")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source))
    import numpy as np
    from PIL import Image
    from libero.libero.envs.env_wrapper import ControlEnv
    from acaa_goal03.physics_cross_skill_v4 import derived_pairs
    registry = json.loads(Path(a.registry).read_text(encoding="utf-8-sig"))
    pairs = derived_pairs(source, config, registry, a.candidate_dir)
    records = []
    for skill, (paths, _) in pairs.items():
        np.random.seed(SEED)
        env = ControlEnv(bddl_file_name=str(paths[0]), use_camera_obs=True,
                         has_offscreen_renderer=True, has_renderer=False,
                         camera_names=["agentview"], camera_heights=256, camera_widths=256)
        try:
            env.seed(SEED)
            obs = env.reset()
            for _ in range(10):
                obs, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                if done:
                    raise ValueError("Unexpected termination")
            state = env.get_sim_state()
            pixels = np.asarray(obs["agentview_image"])
            if pixels.shape != (256, 256, 3) or pixels.dtype != np.uint8:
                raise ValueError("Unexpected image shape")
            path = output / (skill + ".png")
            Image.fromarray(pixels[::-1]).save(path)
            records.append({"skill": skill, "seed": SEED, "file": path.name,
                "state_sha256": hashlib.sha256(state.tobytes()).hexdigest(),
                "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        finally:
            env.close()
    with (output / "capture.json").open("x", encoding="utf-8") as f:
        json.dump({"libero_commit": LIBERO_COMMIT, "orientation": "vertical flip",
                   "scope": "procedural development; no official initial states",
                   "records": records}, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
