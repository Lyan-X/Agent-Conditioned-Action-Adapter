"""Capture official Spatial states 0 and 1 with the verified NVIDIA EGL renderer."""
import argparse
import json
import os
from pathlib import Path
import sys

from . import nvidia_egl, openvla_bridge as bridge, openvla_bridge_guarded as guard
from .standard_language import digest, read_standard_pair, validate_capture


def main():
    p = argparse.ArgumentParser()
    for name in ("libero-source", "config-dir", "output-dir", "project-root", "peer-project-root"):
        p.add_argument("--" + name, required=True)
    for name in ("reserved-bytes", "gpu-index", "egl-index"):
        p.add_argument("--" + name, type=int, required=True)
    p.add_argument("--reserved-uuid", action="append", default=[])
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if not a.execute:
        p.error("An authorized capture is required")
    source = Path(a.libero_source).resolve(strict=True)
    config, output, project = (Path(x).resolve() for x in (a.config_dir, a.output_dir, a.project_root))
    if any(project not in x.parents or x.exists() for x in (config, output)) or config == output or config in output.parents or output in config.parents:
        raise ValueError("Fresh project-owned capture paths required")
    if bridge.git_head(source) != bridge.LIBERO_COMMIT:
        raise ValueError("Unpinned LIBERO source")
    guard.check_storage(project, a.peer_project_root, a.reserved_bytes, 128 * 1024**2)
    with nvidia_egl.nvidia_mapping(bridge):
        bridge.preflight_gpu(a.gpu_index, a.egl_index, a.reserved_uuid)
        config.mkdir(parents=True)
        output.mkdir(parents=True)
        base = source / "libero" / "libero"
        (config / "config.yaml").write_text(json.dumps({"benchmark_root": str(base),
            "bddl_files": str(base / "bddl_files"), "init_states": str(base / "init_files"),
            "assets": str(base / "assets"), "datasets": str(config / "unused_datasets")}), encoding="utf8")
        os.environ["LIBERO_CONFIG_PATH"] = str(config)
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(source))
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
                            raise ValueError("Goal reached during stabilization")
                    rgb = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    if rgb.shape != (256, 256, 3) or rgb.dtype != np.uint8:
                        raise ValueError("Unexpected RGB")
                    name = "t%d_s%d.png" % (task_id, state_id)
                    with (output / name).open("xb") as f:
                        Image.fromarray(rgb).save(f, format="PNG")
                    records.append({"task_id": task_id, "state_id": state_id, "file": name,
                        "instruction": task.language, "initial_state_sha256": digest(states[state_id].tobytes()),
                        "rgb_sha256": digest(rgb.tobytes()), "image_sha256": digest((output / name).read_bytes()),
                        "bddl_sha256": digest(bddl.read_bytes())})
            finally:
                env.close()
        manifest = {"schema": "goal03-standard-capture-v1", "libero_commit": bridge.LIBERO_COMMIT,
            "suite": "libero_spatial", "stabilization_steps": 10, "orientation": "rotate180", "records": records}
        validate_capture(manifest)
        with (output / "capture.json").open("x", encoding="utf8") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)
            f.write("\n")


if __name__ == "__main__":
    main()
