"""Diagnose the retained procedural capture, without changing or replacing it."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from .context_runtime import bddl_paths
from .initial_relations import audit_initial
from .oft_component_audit import upstream_function, verify_sources
from .openvla_bridge import LIBERO_COMMIT, git_head

ROOT = Path(__file__).resolve().parents[2]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser()
    for n in ("upstream", "libero", "candidate-dir", "registry", "capture-dir",
              "protocol", "config-dir", "output-dir"):
        p.add_argument("--" + n, required=True)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if not a.execute:
        p.error("Diagnostic requires --execute")
    plan_raw = Path(a.protocol).read_bytes()
    plan = json.loads(plan_raw)
    for name, digest in plan["source_sha256_lf"].items():
        if sha((ROOT / name).read_text(encoding="utf-8-sig").encode()) != digest:
            raise ValueError("Changed diagnostic source")
    capture = Path(a.capture_dir)
    raw = (capture / "manifest.json").read_bytes()
    if sha(raw) != plan["capture_manifest_sha256"]:
        raise ValueError("Changed retained capture")
    manifest = json.loads(raw)
    if [r["task"] for r in manifest["records"]] != plan["tasks"]:
        raise ValueError("Unexpected task list")
    upstream, libero, config, output = (Path(x).resolve() for x in
        (a.upstream, a.libero, a.config_dir, a.output_dir))
    if git_head(libero) != LIBERO_COMMIT or config.exists() or output.exists():
        raise ValueError("Pinned source and fresh output paths required")
    if os.name == "nt" and any(p.drive.upper() != "D:" for p in (config, output)):
        raise ValueError("Windows outputs must be on D:")
    verify_sources(upstream, ("experiments/robot/libero/libero_utils.py",))
    registry = json.loads(Path(a.registry).read_text(encoding="utf-8-sig"))
    config.mkdir(parents=True)
    output.mkdir(parents=True)
    base = libero / "libero/libero"
    (config / "config.yaml").write_text(json.dumps({"benchmark_root": str(base),
        "bddl_files": str(base / "bddl_files"), "init_states": str(base / "init_files"),
        "assets": str(base / "assets"), "datasets": str(config / "unused")}), encoding="utf8")
    os.environ.update(LIBERO_CONFIG_PATH=str(config), CUDA_VISIBLE_DEVICES="", MUJOCO_GL="glfw",
                      MPLCONFIGDIR=str(config / "mpl"), XDG_CACHE_HOME=str(config / "xdg"))
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(libero))
    import numpy as np
    from PIL import Image
    from libero.libero.envs import OffScreenRenderEnv
    scope = {}
    dummy = upstream_function(upstream / "experiments/robot/libero/libero_utils.py",
                              "get_libero_dummy_action", scope)
    full = upstream_function(upstream / "experiments/robot/libero/libero_utils.py",
                             "get_libero_image", scope)
    def inspect(core, goals):
        positions = {}
        for g in goals:
            name = g[1]
            try:
                positions[name] = [float(x) for x in core.object_states_dict[name].get_geom_state()["pos"]]
            except (KeyError, TypeError, AttributeError):
                positions[name] = None
        return {"relations": audit_initial(core), "target_positions": positions,
                "goals": [bool(core._eval_predicate(g)) for g in goals]}
    rows = []
    for row in manifest["records"]:
        task = row["task"]
        paths, goals = bddl_paths(registry, a.candidate_dir, task)
        state_file = row["state"]["file"]
        if Path(state_file).name != state_file or sha((capture / state_file).read_bytes()) != row["state"]["sha256"]:
            raise ValueError("Changed retained state")
        state = np.load(capture / state_file, allow_pickle=False)
        if sha(state.tobytes()) != row["state"]["array_sha256"]:
            raise ValueError("Changed state array")
        np.random.seed(row["seed"])
        env = OffScreenRenderEnv(bddl_file_name=str(paths[0]), camera_heights=256, camera_widths=256)
        try:
            np.random.seed(row["seed"])
            env.seed(0)
            env.reset()
            obs = env.set_init_state(state)
            before = inspect(env.env, goals)
            for _ in range(plan["wait_steps"]):
                obs, _, done, _ = env.step(dummy("openvla"))
                if done:
                    raise ValueError("Terminated during stabilization")
            after = inspect(env.env, goals)
            result = {"task": task, "original_pair_valid": row["pair_valid"],
                      "before": before, "after": after,
                      "stabilized_state_sha256": sha(env.get_sim_state().tobytes())}
            if task == plan["failed_task"]:
                name = "failed_task_full.png"
                with (output / name).open("xb") as f:
                    Image.fromarray(np.ascontiguousarray(full(obs))).save(f, format="PNG")
                result["diagnostic_image"] = {"file": name, "sha256": sha((output / name).read_bytes())}
            rows.append(result)
        finally:
            env.close()
    result = {"scope": "post_failure_diagnostic_only", "protocol_sha256": sha(plan_raw),
              "capture_manifest_sha256": sha(raw), "records": rows, "model_loaded": False}
    with (output / "diagnosis.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print("Diagnosed", len(rows), "retained layouts", flush=True)


if __name__ == "__main__":
    main()
