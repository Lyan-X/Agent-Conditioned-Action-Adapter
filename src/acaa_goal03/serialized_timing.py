"""Measure one serialized, real S2-to-S1 handoff on a single GPU.

Models run in separate processes. Cold wall time includes model loading and
process transition. Warm components are reported separately.
"""
import hashlib
import json
import os
from pathlib import Path
import time

import acaa_goal03
acaa_goal03.__path__.append(str(Path(__file__).resolve().parent))
from acaa_goal03 import fast_rua, language_normalization
from acaa_goal03 import nvidia_egl, openvla_bridge as bridge, openvla_bridge_guarded as guard


def sha(data):
    return hashlib.sha256(data).hexdigest()


def base():
    return Path(os.environ["ACAA_SERIAL_ROOT"]).resolve(strict=True)


def write_new(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=True, allow_nan=False)
        f.write("\n")


def generate():
    import contextlib
    import sys
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from acaa_goal03.libero_cases import make_case
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("One checked GPU required")
    directory = Path(os.environ["ACAA_SERIAL_S2_MODEL"])
    if fast_rua.sha256_file(directory / "model.safetensors") != fast_rua.MODEL_SHA256:
        raise ValueError("Unexpected S2 checkpoint")
    capture = Path(os.environ["ACAA_SERIAL_CAPTURE"]).resolve(strict=True)
    manifest = json.loads((capture / "manifest.json").read_text(encoding="utf8"))
    row = next(r for r in manifest["layouts"] if (r["task_id"], r["state_id"]) == (3, 0))
    image = capture / "libero_spatial_t3_s0.png"
    if sha(image.read_bytes()) != row["s2_image_sha256"]:
        raise ValueError("Capture changed")
    with Image.open(image) as source:
        frame = source.convert("RGB")
    with contextlib.redirect_stdout(sys.stderr):
        start = time.perf_counter()
        processor = AutoProcessor.from_pretrained(directory, local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(directory, dtype=torch.bfloat16,
            local_files_only=True, attn_implementation="sdpa", device_map={"": 0}).eval()
        torch.cuda.synchronize()
        load_seconds = time.perf_counter() - start
        start = time.perf_counter()
        generated = fast_rua.run_case(make_case(3, 0, "C1", 0), True, frame, processor, model, torch,
                                      guided=True, submit_tool=True)
        wall_seconds = time.perf_counter() - start
    text = language_normalization.normalize(generated["final_text"]) if generated["status"] == "completed" else ""
    write_new(base() / "S2.json", {"generation": generated, "image_sha256": row["s2_image_sha256"],
        "load_seconds": load_seconds, "generation_wall_seconds": wall_seconds, "normalized_text": text})


def replay(arm, manifest, registry, candidate_dir, evidence, exclusions, records, get_state,
           open_env, cfg, prepare, infer, process, dummy, max_steps, write):
    from acaa_goal03 import context_runtime as runtime
    from acaa_goal03.paired_sim import run_exclusive
    if arm != "F":
        raise ValueError("Unexpected serial replay arm")
    layouts = runtime.validate_manifest(manifest, registry, evidence, exclusions)
    row = next(r for r in layouts if (r["task_id"], r["state_id"]) == (3, 0))
    generated = json.loads((base() / "S2.json").read_text(encoding="utf8"))
    if generated["image_sha256"] != row["s2_image_sha256"]:
        raise ValueError("S2 observation changed")
    paths, predicates = runtime.bddl_paths(registry, candidate_dir, 3)
    env = open_env(paths[0])
    traced = bridge.TraceEnv(env)
    started = time.monotonic_ns()
    first = False
    def timed_infer(obs, text):
        nonlocal first
        actions = list(infer(obs, text))
        if not first:
            write_new(base() / "first_action.json", {"monotonic_ns": time.monotonic_ns(),
                "s1_start_monotonic_ns": started})
            first = True
        return actions
    try:
        text = generated["normalized_text"]
        result = (run_exclusive(cfg, traced, get_state(3, 0), text, predicates[0], predicates[1],
                    prepare, timed_infer, process, dummy, max_steps, evaluate=env.env._eval_predicate)
                  if text else {"success": False, "failure": "upstream_no_text", "steps": 0})
        observed = result.get("first_observation_sha256")
        if observed is not None and observed != row["initial_observation_sha256"]:
            raise ValueError("Serial observation changed")
        write({"type": "context_episode", "arm": "SERIAL", "family": "C1", "layout": "libero_spatial_t3_s0",
            "variant": 0, "task_id": 3, "state_id": 0, "text": text,
            **{k: row[k] for k in ("initial_state_sha256", "initial_observation_sha256",
                                  "initial_relations_sha256", "initial_relation_audit")},
            **result, "status": "completed", "seconds": (time.monotonic_ns() - started) / 1e9,
            "trace": traced.trace, "events": {}})
    finally:
        env.close()


def main():
    mode = os.environ["ACAA_SERIAL_MODE"]
    if mode == "generate":
        with nvidia_egl.nvidia_mapping(bridge):
            bridge.preflight_gpu(int(os.environ["ACAA_SERIAL_GPU"]), int(os.environ["ACAA_SERIAL_EGL"]),
                                 json.loads(os.environ["ACAA_SERIAL_RESERVED"]))
            generate()
    elif mode == "replay":
        from acaa_goal03 import context_runtime as runtime, verified_development_openvla
        original = runtime.replay
        try:
            runtime.replay = replay
            verified_development_openvla.main()
        finally:
            runtime.replay = original
    else:
        raise ValueError("Unexpected serial phase")


if __name__ == "__main__":
    main()
