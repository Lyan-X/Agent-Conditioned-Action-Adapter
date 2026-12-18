"""Exercise the pinned OFT evaluation loops in a procedural LIBERO scene.

The policy is deterministic and untrained. The image resize uses OpenCV as a
stand-in for the unavailable TensorFlow pipeline. No official initial-state
assets or pretrained model are loaded.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import types
from collections import deque

from .inventory import inventory
from .oft_component_audit import upstream_function, verify_sources
from .openvla_bridge import (LIBERO_COMMIT, TraceEnv, compare_traces, git_head,
                             run_official, run_thin)

FILES = ("experiments/robot/libero/run_libero_eval.py",
         "experiments/robot/libero/libero_utils.py",
         "experiments/robot/robot_utils.py",
         "experiments/robot/openvla_utils.py")


def main():
    parser = argparse.ArgumentParser()
    for name in ("upstream", "libero-source", "config-dir", "output"):
        parser.add_argument("--" + name, required=True)
    a = parser.parse_args()
    upstream, libero, config, output = (Path(x).resolve() for x in
        (a.upstream, a.libero_source, a.config_dir, a.output))
    if config.exists() or output.exists() or git_head(libero) != LIBERO_COMMIT:
        raise ValueError("Use fresh paths and the pinned LIBERO source")
    hashes = verify_sources(upstream, FILES)
    config.mkdir(parents=True, exist_ok=False)
    base = libero / "libero/libero"
    (config / "config.yaml").write_text(json.dumps({
        "benchmark_root": str(base), "bddl_files": str(base / "bddl_files"),
        "init_states": str(base / "init_files"), "assets": str(base / "assets"),
        "datasets": str(config / "unused_datasets")}), encoding="utf8")
    os.environ.update(LIBERO_CONFIG_PATH=str(config), CUDA_VISIBLE_DEVICES="",
                      MUJOCO_GL="glfw")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(libero))
    import cv2
    import numpy as np
    from libero.libero.envs import OffScreenRenderEnv

    module = types.ModuleType("goal03_pinned_loop_audit")
    scope = module.__dict__
    cfg = types.SimpleNamespace(model_family="openvla", num_steps_wait=10,
                                num_open_loop_steps=8, use_film=False, task_suite_name="libero_spatial")
    scope.update(np=np, math=math, deque=deque, NUM_ACTIONS_CHUNK=8,
                 TASK_MAX_STEPS={"libero_spatial": 16}, log_message=lambda *args: None)
    robot = upstream / "experiments/robot/robot_utils.py"
    utils = upstream / "experiments/robot/libero/libero_utils.py"
    evaluator = upstream / "experiments/robot/libero/run_libero_eval.py"
    for name in ("normalize_gripper_action", "invert_gripper_action"):
        upstream_function(robot, name, scope)
    for name in ("get_libero_dummy_action", "get_libero_image", "get_libero_wrist_image",
                 "quat2axisangle"):
        upstream_function(utils, name, scope)

    def resize(image, size):
        return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)

    scope["resize_image_for_policy"] = resize
    for name in ("prepare_observation", "process_action", "run_episode"):
        upstream_function(evaluator, name, scope)
    calls = []

    def synthetic_action(_cfg, _model, obs, text, **kwargs):
        from .openvla_bridge import observation_hash
        digest = observation_hash(obs)
        calls.append({"observation_sha256": digest, "text": text})
        seed = int(digest[:8], 16)
        rng = np.random.default_rng(seed)
        chunk = rng.uniform(-0.015, 0.015, size=(8, 7)).astype(np.float32)
        chunk[:, 6] = 1.0
        return list(chunk)

    scope["get_action"] = synthetic_action
    task = next(r for r in inventory(libero) if r["suite"] == "libero_spatial" and r["task_id"] == 3)
    bddl = base / "bddl_files/libero_spatial" / (task["name"] + ".bddl")
    np.random.seed(3300501)
    started = time.perf_counter()
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
    try:
        env.seed(3300501)
        env.reset()
        state = env.get_sim_state().copy()
        env.seed(0)
        traced0 = TraceEnv(env)
        dummy = scope["get_libero_dummy_action"]
        components = (None, None, None, None, None)
        b0 = run_official(module, cfg, traced0, state, "synthetic audit", components, 224)
        calls0 = list(calls)
        calls.clear()
        env.seed(0)
        traced1 = TraceEnv(env)
        b1 = run_thin(cfg, traced1, state, "synthetic audit", lambda obs: module.prepare_observation(obs, 224),
                      lambda obs, text: synthetic_action(cfg, None, obs, text),
                      module.process_action, dummy, 16)
        if b0["first_block"] != b1["first_block"] or b0["first_observation_sha256"] != b1["first_observation_sha256"]:
            raise AssertionError("First block or observation differs")
        if calls0 != calls or compare_traces(traced0.trace, traced1.trace) is not None:
            raise AssertionError("Query observations or executed actions differ")
        if b0["success"] != b1["success"] or len(traced0.trace) != 26:
            raise AssertionError("Unexpected synthetic episode outcome")
        result = {"scope": "Procedural scene, deterministic untrained policy and OpenCV resize surrogate.",
                  "official_initial_states_opened": False, "pretrained_model_loaded": False,
                  "source_sha256": hashes, "libero_commit": LIBERO_COMMIT,
                  "task_id": 3, "procedural_seed": 3300501,
                  "initial_state_sha256": hashlib.sha256(state.tobytes()).hexdigest(),
                  "b0_success": b0["success"], "b1_success": b1["success"],
                  "first_observation_sha256": b0["first_observation_sha256"],
                  "first_block_equal": True, "query_observations_equal": True,
                  "trace_equal": True, "query_count": len(calls0), "trace_steps": len(traced0.trace),
                  "queries": calls0, "b0_trace": traced0.trace, "b1_trace": traced1.trace,
                  "seconds": round(time.perf_counter() - started, 3)}
    finally:
        env.close()
    with output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print("Procedural B0/B1 loop parity passed", result["trace_steps"], result["query_count"], flush=True)


if __name__ == "__main__":
    main()
