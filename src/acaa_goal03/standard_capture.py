"""Capture only the preregistered official Spatial regression states 0 and 1."""
import argparse
import json
import os
from pathlib import Path
import sys

from .openvla_bridge import LIBERO_COMMIT, git_head
from .standard_language import digest, read_standard_pair, validate_capture


def main():
    p = argparse.ArgumentParser()
    for name in ("libero-source", "sim-site", "config-dir", "output-dir"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if not a.execute:
        p.error("Capture requires --execute")
    source, site = Path(a.libero_source).resolve(), Path(a.sim_site).resolve()
    config, output = Path(a.config_dir).resolve(), Path(a.output_dir).resolve()
    if os.name == "nt" and (config.drive.upper() != "D:" or output.drive.upper() != "D:"):
        raise ValueError("Windows outputs must be on D:")
    if git_head(source) != LIBERO_COMMIT or not site.is_dir():
        raise ValueError("Pinned LIBERO source and existing simulator environment required")
    if config.exists() or output.exists() or config == output or config in output.parents or output in config.parents:
        raise ValueError("Fresh distinct configuration and output directories required")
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
    sys.path.append(str(site))
    import numpy as np
    from PIL import Image
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    records = []
    for task_id in range(10):
        task = suite.get_task(task_id)
        bddl = base / "bddl_files" / task.problem_folder / task.bddl_file
        state_file = base / "init_files" / task.problem_folder / task.init_states_file
        states = read_standard_pair(state_file)
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
        env.seed(0)
        try:
            for state_id in (0, 1):
                env.reset()
                obs = env.set_init_state(states[state_id])
                for _ in range(10):
                    obs, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                    if done:
                        raise RuntimeError("Episode ended during stabilization")
                rgb = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                if rgb.shape != (256, 256, 3) or rgb.dtype != np.uint8:
                    raise ValueError("Unexpected camera format")
                name = "t%d_s%d.png" % (task_id, state_id)
                with (output / name).open("xb") as stream:
                    Image.fromarray(rgb).save(stream, format="PNG")
                records.append({"task_id": task_id, "state_id": state_id, "file": name,
                    "instruction": task.language, "initial_state_sha256": digest(states[state_id].tobytes()),
                    "rgb_sha256": digest(rgb.tobytes()), "image_sha256": digest((output / name).read_bytes()),
                    "bddl_sha256": digest(bddl.read_bytes())})
        finally:
            env.close()
    manifest = {"schema": "goal03-standard-capture-v1", "libero_commit": LIBERO_COMMIT,
                "suite": "libero_spatial", "stabilization_steps": 10,
                "orientation": "rotate180", "records": records}
    validate_capture(manifest)
    with (output / "capture.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
