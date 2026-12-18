"""Verify captured standard frames by restoring the same authorized states."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from .context_runtime import canonical_json_hash
from .openvla_bridge import LIBERO_COMMIT, git_head
from .standard_language import digest, read_standard_pair, validate_capture
from .standard_replay import MatchingTraceEnv, matches_bddl


def main():
    parser = argparse.ArgumentParser()
    for name in ("libero-source", "sim-site", "config-dir", "capture", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        parser.error("Verification requires --execute")
    source, site = Path(args.libero_source).resolve(), Path(args.sim_site).resolve()
    config, output, capture = (Path(x).resolve() for x in (args.config_dir, args.output, args.capture))
    if os.name == "nt" and (config.drive.upper() != "D:" or output.drive.upper() != "D:"):
        raise ValueError("Windows outputs must be on D:")
    if config.exists() or output.exists() or git_head(source) != LIBERO_COMMIT or not site.is_dir():
        raise ValueError("Fresh outputs and pinned existing environment required")
    manifest = json.loads(capture.read_text(encoding="utf8"))
    rows = validate_capture(manifest)
    for row in rows.values():
        if digest((capture.parent / row["file"]).read_bytes()) != row["image_sha256"]:
            raise ValueError("Changed capture image")
    config.mkdir(parents=True)
    base = source / "libero" / "libero"
    (config / "config.yaml").write_text(json.dumps({
        "benchmark_root": str(base), "bddl_files": str(base / "bddl_files"),
        "init_states": str(base / "init_files"), "assets": str(base / "assets"),
        "datasets": str(config / "unused_datasets")}), encoding="utf8")
    os.environ.update(LIBERO_CONFIG_PATH=str(config), CUDA_VISIBLE_DEVICES="",
                      MUJOCO_GL="glfw", PYTHONDONTWRITEBYTECODE="1")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source))
    sys.path.append(str(site))
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    with output.open("x", encoding="utf8", newline="\n") as stream:
        def write(row):
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            stream.flush()
        write({"type": "session", "capture_sha256": canonical_json_hash(manifest),
               "libero_commit": LIBERO_COMMIT, "scope": "CPU stabilization and RGB replay only"})
        for task_id in range(10):
            task = suite.get_task(task_id)
            bddl = base / "bddl_files" / task.problem_folder / task.bddl_file
            state_file = base / "init_files" / task.problem_folder / task.init_states_file
            states = read_standard_pair(state_file)
            env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
            env.seed(0)
            try:
                for state_id in (0, 1):
                    ref = rows[task_id, state_id]
                    row = {"type": "check", "task_id": task_id, "state_id": state_id}
                    try:
                        if (task.language != ref["instruction"] or
                            digest(states[state_id].tobytes()) != ref["initial_state_sha256"] or
                            not matches_bddl(bddl.read_bytes(), ref["bddl_sha256"])):
                            raise ValueError("Task or state differs")
                        traced = MatchingTraceEnv(env, ref["rgb_sha256"])
                        traced.reset()
                        traced.set_init_state(states[state_id])
                        for _ in range(10):
                            _, _, done, _ = traced.step([0, 0, 0, 0, 0, 0, -1])
                            if done:
                                raise ValueError("Ended during stabilization")
                        row["status"] = "matched"
                    except Exception as exc:
                        row.update(status="error", error=type(exc).__name__ + ": " + str(exc))
                    write(row)
            finally:
                env.close()


if __name__ == "__main__":
    main()
