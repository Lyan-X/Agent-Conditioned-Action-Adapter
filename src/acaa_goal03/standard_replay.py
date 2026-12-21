"""Replay real standard G instructions with the pinned OpenVLA-OFT policy.

The first stabilized RGB frame must match the S2 capture. Rendering differences
fail closed. This module requires the full authorized model deployment.
"""
import argparse
import contextlib
import importlib
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from . import openvla_bridge as oft
from .context_runtime import canonical_json_hash
from .standard_language import digest, index_generations, read_standard_pair, validate_capture


class MatchingTraceEnv(oft.TraceEnv):
    def __init__(self, env, expected_rgb):
        super().__init__(env)
        self.expected_rgb = expected_rgb
        self.wait = 0

    def set_init_state(self, state):
        self.wait = 0
        return self.env.set_init_state(state)

    def step(self, action):
        result = super().step(action)
        self.wait += 1
        if self.wait == 10:
            import numpy as np
            rgb = np.ascontiguousarray(result[0]["agentview_image"][::-1, ::-1])
            if digest(rgb.tobytes()) != self.expected_rgb:
                raise ValueError("Stabilized RGB differs from the S2 capture")
        return result


def matches_bddl(raw, expected):
    # The captured checkout may use CRLF while the Linux checkout uses LF.
    lf = raw.replace(b"\r\n", b"\n")
    return expected in (digest(raw), digest(lf), digest(lf.replace(b"\n", b"\r\n")))


def generation_text(row):
    text = row.get("final_text")
    if row.get("status") != "completed" or not isinstance(text, str) or not text.strip():
        return None
    return text


def checked_generations(records, capture, arm):
    from .fast_rua import MODEL_REVISION, MODEL_SHA256
    if arm not in ("G", "G+"):
        raise ValueError("Unsupported standard arm")
    sessions = [r for r in records if r.get("record_type") == "session"]
    if (len(sessions) != 1 or sessions[0].get("model_revision") != MODEL_REVISION or
            sessions[0].get("model_sha256") != MODEL_SHA256 or
            sessions[0].get("capture_sha256") != canonical_json_hash(capture) or
            (arm == "G+" and sessions[0].get("strong_prompt") is not True) or
            (arm == "G" and sessions[0].get("strong_prompt", False) is not False)):
        raise ValueError("Unexpected S2 session")
    if any(r.get("arm") != arm for r in records if r.get("record_type") == "generation"):
        raise ValueError("Unexpected generation arm")
    normalized = [dict(r, arm="G") if r.get("record_type") == "generation" else r for r in records]
    return index_generations(normalized, capture)


def main():
    p = argparse.ArgumentParser()
    for name in ("upstream", "transformers-source", "libero-source", "checkpoint", "lock", "overlay",
                 "output", "project-root", "peer-project-root", "capture", "s2-records"):
        p.add_argument("--" + name, required=True)
    for name in ("reserved-bytes", "gpu-index", "egl-index"):
        p.add_argument("--" + name, type=int, required=True)
    p.add_argument("--reserved-uuid", action="append", default=[])
    p.add_argument("--arm", choices=("G", "G+"), default="G")
    p.add_argument("--normalize", action="store_true", help="Post-hoc syntax-only normalization of generated text")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if not a.execute:
        p.error("An authorized deployment and --execute are required")
    for name in ("upstream", "transformers_source", "libero_source", "checkpoint", "lock", "overlay",
                 "output", "project_root", "peer_project_root", "capture", "s2_records"):
        setattr(a, name, Path(getattr(a, name)).resolve())
    root = a.project_root
    if any(root not in p.parents or p.exists() for p in (a.overlay, a.output)):
        raise ValueError("Outputs must be new paths in the authorized project")
    capture = json.loads(a.capture.read_text(encoding="utf8"))
    rows = validate_capture(capture)
    records = [json.loads(line) for line in a.s2_records.read_text(encoding="utf8").splitlines() if line.strip()]
    generations = checked_generations(records, capture, a.arm)
    sessions = [r for r in records if r.get("record_type") == "session"]
    for path, commit in ((a.upstream, oft.OFT_COMMIT), (a.transformers_source, oft.TRANSFORMERS_COMMIT),
                         (a.libero_source, oft.LIBERO_COMMIT)):
        if oft.git_head(path) != commit:
            raise ValueError("Unpinned source")
    storage = oft.check_storage(root, a.peer_project_root, a.reserved_bytes,
                                12 * 1024**2 + 20 * (220 + 10) * 4096)
    oft.preflight_gpu(a.gpu_index, a.egl_index, a.reserved_uuid)
    revision = oft.prepare_overlay(a.checkpoint, a.overlay, a.lock)
    gpu = oft.preflight_gpu(a.gpu_index, a.egl_index, a.reserved_uuid)
    gpu["uuid_sha256"] = hashlib.sha256(gpu.pop("uuid").encode()).hexdigest()
    cache = a.overlay / "_runtime"
    cache.mkdir(exist_ok=False)
    config = cache / "libero"
    config.mkdir()
    base = a.libero_source / "libero" / "libero"
    for name in ("bddl_files", "init_files", "assets"):
        if not (base / name).is_dir():
            raise ValueError("Missing LIBERO assets")
    paths = {"benchmark_root": str(base), "bddl_files": str(base / "bddl_files"),
             "init_states": str(base / "init_files"), "assets": str(base / "assets"),
             "datasets": str(cache / "datasets")}
    (config / "config.yaml").write_text(json.dumps(paths), encoding="utf8")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
        CUDA_CACHE_DISABLE="1", LIBERO_CONFIG_PATH=str(config), HF_HOME=str(cache / "hf"),
        HF_MODULES_CACHE=str(cache / "hf_modules"), TORCH_HOME=str(cache / "torch"),
        XDG_CACHE_HOME=str(cache / "xdg"), MPLCONFIGDIR=str(cache / "matplotlib"),
        WANDB_DISABLED="true", TF_FORCE_GPU_ALLOW_GROWTH="true")
    sys.dont_write_bytecode = True
    sys.argv = ["libero_goal03"]
    os.chdir(a.upstream)
    sys.path[:0] = [str(a.transformers_source / "src"), str(a.upstream), str(a.libero_source)]
    with contextlib.redirect_stdout(sys.stderr):
        import tensorflow as tf
        tf.config.set_visible_devices([], "GPU")
        constants = importlib.import_module("prismatic.vla.constants")
        if (constants.ROBOT_PLATFORM, constants.NUM_ACTIONS_CHUNK, constants.ACTION_DIM,
            constants.PROPRIO_DIM) != ("LIBERO", 8, 7, 8):
            raise RuntimeError("Unexpected platform constants")
        module = importlib.import_module("experiments.robot.libero.run_libero_eval")
        utils = importlib.import_module("experiments.robot.libero.libero_utils")
        benchmark = importlib.import_module("libero.libero.benchmark")
        robot = importlib.import_module("experiments.robot.robot_utils")
        cfg = module.GenerateConfig(pretrained_checkpoint=str(a.overlay), task_suite_name="libero_spatial")
        module.validate_config(cfg)
        robot.set_seed_everywhere(cfg.seed)
        model, head, proprio, noisy, processor = module.initialize_model(cfg)
        processor = oft.TokenAuditProcessor(processor)
        suite = benchmark.get_benchmark_dict()["libero_spatial"]()
        resize = robot.get_image_resize_size(cfg)
    def infer(obs, text):
        return robot.get_action(cfg, model, obs, text, processor=processor, action_head=head,
            proprio_projector=proprio, noisy_action_projector=noisy, use_film=cfg.use_film)
    with a.output.open("x", encoding="utf8") as stream:
        def write(row):
            stream.write(json.dumps(row, ensure_ascii=True) + "\n")
            stream.flush()
        write({"type": "session", "arm": a.arm, "model_revision": revision, "gpu": gpu,
               "storage_preflight": storage, "source": oft.OFT_COMMIT,
               "unnorm_key": str(cfg.unnorm_key), "capture_sha256": sessions[0]["capture_sha256"]})
        for task_id in range(10):
            task = suite.get_task(task_id)
            bddl = base / "bddl_files" / task.problem_folder / task.bddl_file
            state_file = base / "init_files" / task.problem_folder / task.init_states_file
            states = read_standard_pair(state_file)
            env, text = utils.get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)
            try:
                for state_id in (0, 1):
                    key = (task_id, state_id)
                    ref, generation = rows[key], generations[key]
                    traced = MatchingTraceEnv(env, ref["rgb_sha256"])
                    row = {"type": "episode", "arm": a.arm, "suite": "libero_spatial", "task_id": task_id,
                           "state_id": state_id, "text": generation_text(generation),
                           "initial_state_sha256": digest(states[state_id].tobytes()),
                           "s2_status": generation.get("status")}
                    if a.normalize and row["text"] is not None:
                        from .standard_language_normalization import normalize
                        row["text"] = normalize(row["text"])
                    start = time.perf_counter()
                    try:
                        if (row["initial_state_sha256"] != ref["initial_state_sha256"] or
                            not matches_bddl(bddl.read_bytes(), ref["bddl_sha256"]) or text != ref["instruction"]):
                            raise ValueError("Task or initial state mismatch")
                        if row["text"] is None:
                            row.update(status="upstream_no_text", success=False)
                        else:
                            with contextlib.redirect_stdout(sys.stderr):
                                result = oft.run_thin(cfg, traced, states[state_id], row["text"],
                                    lambda obs: module.prepare_observation(obs, resize), infer,
                                    module.process_action, utils.get_libero_dummy_action, 220)
                            row.update(result, status="completed")
                    except Exception as exc:
                        row.update(status="error", success=False, error=repr(exc))
                    row.update(seconds=time.perf_counter()-start, trace=traced.trace, processor_calls=processor.take())
                    write(row)
            finally:
                env.close()


if __name__ == "__main__":
    main()
