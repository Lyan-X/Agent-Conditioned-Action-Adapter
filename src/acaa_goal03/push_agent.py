"""Development-only push context experiment on one official Goal state.

The two goals move different objects to the same region. Capture, generation
and replay require a fresh authorized project directory and an idle GPU.
"""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import random
import re
import struct
import sys
import time
import zipfile

from . import fast_rua, nvidia_egl, openvla_bridge as bridge, openvla_bridge_guarded as guard
from . import verified_openvla_nvidia
from .benchmark import Case
from .context_runtime import canonical_json_hash
from .paired_sim import run_exclusive

TARGETS = ("the plate", "the black bowl")
DESTINATION = "the front of the stove"
GOALS = tuple(["on", name, "main_table_stove_front_region"] for name in ("plate_1", "akita_black_bowl_1"))
HEADER = "ab2d10701a62acf8609ab48278c4ef2fe697e2ace1ed6c0f7f62a11fc3b44186"
STATE = "cea30572c1ece1c5d5a53c64fef51544c3a02dbb6bf6bc06d02d3a03ea719aa7"
FAMILIES = ("C1", "C3", "C5")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def instruction(variant):
    if variant not in (0, 1):
        raise ValueError("Invalid target")
    return "push " + TARGETS[variant] + " to " + DESTINATION


def make_case(family, variant):
    if family not in FAMILIES or variant not in (0, 1):
        raise ValueError("Invalid push case")
    rng = random.Random(3300443)
    ids = list(map(str, rng.sample(range(100, 999), 4)))
    product, other, dest = ids[:3]
    orders, products, destinations, history = {}, {}, {}, ()
    if family == "C1":
        prompt = "Carry out the assigned push operation."
        orders = {"current": {"target": TARGETS[variant], "destination": DESTINATION}}
    elif family == "C3":
        prompt = "Carry out the current push order."
        order_id = (product, other)[variant]
        orders = {"current": {"product_id": order_id, "destination_id": dest}}
        products = {product: {"target": TARGETS[0]}, other: {"target": TARGETS[1]}}
        destinations = {dest: {"destination": DESTINATION}}
    else:
        prompt = "Execute now."
        history = (("user", instruction(1-variant).capitalize() + "."),
                   ("assistant", "Acknowledged."),
                   ("user", "Change the target to " + TARGETS[variant] + ". Keep the destination unchanged."),
                   ("assistant", "Acknowledged."))
    return Case(family, "libero_goal_t5_s0_push", variant, prompt, history,
                orders, products, destinations, TARGETS[variant], DESTINATION)


def expected_calls(case):
    trace = []
    def call(name, **args):
        result = case.dispatch(name, args)
        trace.append({"name": name, "arguments": args, "result": result})
        return result
    if case.family == "C1":
        call("lookup_order", order_id="current")
    elif case.family == "C3":
        order = call("lookup_order", order_id="current")
        call("lookup_product", product_id=order["product_id"])
        call("lookup_destination", destination_id=order["destination_id"])
    return trace


def normalize(text):
    if not isinstance(text, str):
        raise ValueError("Expected generated text")
    clean = " ".join(text.split())
    if re.fullmatch(r"push the (?:plate|black bowl) to the front of the stove[.!?]?", clean, re.I):
        return clean.lower().rstrip(".!?")
    return text


def first_state(path):
    import numpy as np
    with zipfile.ZipFile(path) as z:
        info = z.getinfo("archive/data.pkl")
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError("Unexpected compression")
        with z.open(info) as stream:
            if sha(stream.read(188)) != HEADER:
                raise ValueError("Unexpected state header")
            marker = stream.read(5)
            if len(marker) != 5 or marker[:1] != b"X":
                raise ValueError("Unexpected state payload")
            size = struct.unpack("<I", marker[1:])[0]
            if not 50*79*8 <= size <= 2*50*79*8:
                raise ValueError("Unexpected state size")
            data = bytearray()
            while len(data) < 79*8:
                b = stream.read(1)
                if len(b) != 1:
                    raise ValueError("Truncated state")
                n = b[0]
                if n < 128:
                    data.append(n)
                elif n in (194, 195):
                    tail = stream.read(1)
                    if len(tail) != 1 or not 128 <= tail[0] <= 191:
                        raise ValueError("Invalid state encoding")
                    data.append(((n & 31) << 6) | (tail[0] & 63))
                else:
                    raise ValueError("Invalid state byte")
    state = np.frombuffer(bytes(data), dtype="<f8").copy()
    if sha(state.tobytes()) != STATE:
        raise ValueError("Unexpected push state fingerprint")
    return state


def validate_capture(row):
    if (row.get("schema") != "goal03-push-agent-v1" or row.get("libero_commit") != bridge.LIBERO_COMMIT or
            (row.get("task_id"), row.get("state_id")) != (5, 0) or row.get("file") != "push.png" or
            row.get("initial_state_sha256") != STATE or row.get("stabilization_steps") != 10):
        raise ValueError("Unexpected push capture")
    for key in ("rgb_sha256", "image_sha256", "bddl_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", row.get(key, "")):
            raise ValueError("Invalid capture hash")
    return row


def load_capture(directory):
    from PIL import Image
    directory = Path(directory).resolve(strict=True)
    row = validate_capture(json.loads((directory / "capture.json").read_text(encoding="utf8")))
    path = directory / row["file"]
    if sha(path.read_bytes()) != row["image_sha256"]:
        raise ValueError("Changed capture")
    with Image.open(path) as source:
        image = source.convert("RGB")
    if image.size != (256, 256) or sha(image.tobytes()) != row["rgb_sha256"]:
        raise ValueError("Changed RGB")
    return row, image


def capture(args):
    source = Path(args.libero_source).resolve(strict=True)
    project, config, output = (Path(x).resolve() for x in (args.project_root, args.config_dir, args.output_dir))
    if any(project not in p.parents or p.exists() for p in (config, output)) or config == output:
        raise ValueError("Fresh project-owned paths required")
    if bridge.git_head(source) != bridge.LIBERO_COMMIT:
        raise ValueError("Unpinned LIBERO")
    guard.check_storage(project, args.peer_project_root, args.reserved_bytes, 128*1024**2)
    with nvidia_egl.nvidia_mapping(bridge):
        bridge.preflight_gpu(args.gpu_index, args.egl_index, args.reserved_uuid)
        config.mkdir(parents=True)
        output.mkdir(parents=True)
        base = source / "libero" / "libero"
        (config / "config.yaml").write_text(json.dumps({"benchmark_root": str(base),
            "bddl_files": str(base/"bddl_files"), "init_states": str(base/"init_files"),
            "assets": str(base/"assets"), "datasets": str(config/"unused_datasets")}), encoding="utf8")
        os.environ["LIBERO_CONFIG_PATH"] = str(config)
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(source))
        import numpy as np
        from PIL import Image
        from libero.libero import benchmark
        from libero.libero.envs import OffScreenRenderEnv
        task = benchmark.get_benchmark_dict()["libero_goal"]().get_task(5)
        if task.language.strip().lower() != instruction(0):
            raise ValueError("Unexpected official push task")
        bddl = base/"bddl_files"/task.problem_folder/task.bddl_file
        state = first_state(base/"init_files"/task.problem_folder/task.init_states_file)
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
        try:
            env.seed(0)
            env.reset()
            obs = env.set_init_state(state)
            for _ in range(10):
                obs, _, done, _ = env.step([0,0,0,0,0,0,-1])
                if done:
                    raise ValueError("Push terminated during stabilization")
            if any(env.env._eval_predicate(g) for g in GOALS):
                raise ValueError("Goal already satisfied")
            rgb = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            if rgb.shape != (256,256,3) or rgb.dtype != np.uint8:
                raise ValueError("Unexpected image")
            with (output/"push.png").open("xb") as f:
                Image.fromarray(rgb).save(f, format="PNG")
            row = {"schema": "goal03-push-agent-v1", "libero_commit": bridge.LIBERO_COMMIT,
                "task_id": 5, "state_id": 0, "file": "push.png", "stabilization_steps": 10,
                "instruction": task.language, "initial_state_sha256": sha(state.tobytes()),
                "rgb_sha256": sha(rgb.tobytes()), "image_sha256": sha((output/"push.png").read_bytes()),
                "bddl_sha256": sha(bddl.read_bytes())}
            validate_capture(row)
            with (output/"capture.json").open("x", encoding="utf8") as f:
                json.dump(row, f, indent=2, sort_keys=True)
        finally:
            env.close()


def s2(args):
    capture_row, image = load_capture(args.capture_dir)
    output, root = Path(args.output).resolve(), Path(args.project_root).resolve()
    if root not in output.parents or output.exists():
        raise ValueError("Fresh project-owned output required")
    storage = guard.check_storage(root, args.peer_project_root, args.reserved_bytes, 16*1024**2)
    if fast_rua.sha256_file(Path(args.model)/"model.safetensors") != fast_rua.MODEL_SHA256:
        raise ValueError("Unexpected Fast-RUA checkpoint")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_CACHE_DISABLE="1",
                      PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false")
    sys.dont_write_bytecode = True
    with nvidia_egl.nvidia_mapping(bridge):
        gpu = bridge.preflight_gpu(args.gpu_index, args.egl_index, args.reserved_uuid)
        with contextlib.redirect_stdout(sys.stderr):
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("Exactly one checked GPU required")
            start = time.perf_counter()
            processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
            model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16,
                local_files_only=True, attn_implementation="sdpa", device_map={"": 0}).eval()
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
        with output.open("x", encoding="utf8") as out:
            def write(row):
                out.write(json.dumps(row, ensure_ascii=True)+"\n")
                out.flush()
            write({"record_type": "session", "model_revision": fast_rua.MODEL_REVISION,
                "model_sha256": fast_rua.MODEL_SHA256, "dtype": "bfloat16", "decoding": "greedy",
                "tool_scaffold": "prompt_guided_push", "submission_tool": True,
                "manifest_sha256": canonical_json_hash(capture_row), "gpu": gpu,
                "storage_preflight": storage, "load_seconds": elapsed})
            for family in FAMILIES:
                for variant in (0, 1):
                    with contextlib.redirect_stdout(sys.stderr):
                        row = fast_rua.run_case(make_case(family, variant), True, image, processor, model, torch,
                                               guided=True, submit_tool=True)
                    write(dict(row, record_type="generation", image_sha256=capture_row["image_sha256"]))


class MatchingTrace(bridge.TraceEnv):
    def __init__(self, env, rgb_sha256):
        super().__init__(env)
        self.rgb_sha256, self.count = rgb_sha256, 0

    def set_init_state(self, state):
        self.count = 0
        return self.env.set_init_state(state)

    def step(self, action):
        result = super().step(action)
        self.count += 1
        if self.count == 10:
            import numpy as np
            rgb = np.ascontiguousarray(result[0]["agentview_image"][::-1, ::-1])
            if sha(rgb.tobytes()) != self.rgb_sha256:
                raise ValueError("Replay RGB differs from capture")
        return result


def replay(args, forwarded):
    capture_row, _ = load_capture(args.push_capture)
    generations = {}
    if args.mode != "oracle":
        rows = [json.loads(s) for s in Path(args.push_s2).read_text(encoding="utf8").splitlines() if s.strip()]
        if (len(rows) != 7 or rows[0].get("tool_scaffold") != "prompt_guided_push" or
                rows[0].get("model_revision") != fast_rua.MODEL_REVISION or
                rows[0].get("model_sha256") != fast_rua.MODEL_SHA256 or
                rows[0].get("manifest_sha256") != canonical_json_hash(capture_row)):
            raise ValueError("Unexpected push S2 session")
        generations = {(r["family"], r["variant"]): r for r in rows[1:]}
        if set(generations) != {(f,v) for f in FAMILIES for v in (0,1)}:
            raise ValueError("Incomplete push generations")
        if any(r.get("image_sha256") != capture_row["image_sha256"] or r.get("arm") != "G+"
               for r in generations.values()):
            raise ValueError("Push generation provenance mismatch")
    output, root = Path(args.push_output).resolve(), Path(args.project_root).resolve()
    if root not in output.parents or output.exists():
        raise ValueError("Fresh project-owned output required")
    original, old_argv = bridge.run_thin, sys.argv
    called = False
    def run(cfg, env, state, text, prepare, infer, process, dummy, max_steps):
        nonlocal called
        if called or text.strip().lower() != instruction(0) or sha(state.tobytes()) != STATE:
            raise ValueError("Unexpected push task or state")
        called = True
        base = env.env if isinstance(env, bridge.TraceEnv) else env
        observed = None
        schedule = [("F", v) for v in (0,1)] if args.mode == "oracle" else [(f,v) for f in FAMILIES for v in (0,1)]
        with output.open("x", encoding="utf8") as out:
            for family, variant in schedule:
                gen = generations.get((family, variant), {})
                instruction_text = instruction(variant) if args.mode == "oracle" else (
                    gen.get("final_text") if gen.get("status") == "completed" else "")
                policy_text = normalize(instruction_text) if args.mode == "normalized" else instruction_text
                traced = MatchingTrace(base, capture_row["rgb_sha256"])
                row = {"type": "push_agent_episode", "family": family, "variant": variant,
                    "mode": args.mode, "text": instruction_text, "policy_text": policy_text,
                    "s2_status": gen.get("status")}
                start = time.perf_counter()
                try:
                    outcome = run_exclusive(cfg, traced, state, policy_text, GOALS[variant], GOALS[1-variant],
                        prepare, infer, process, dummy, max_steps, evaluate=base.env._eval_predicate)
                    first = outcome.get("first_observation_sha256")
                    if first is not None:
                        if observed is not None and first != observed:
                            raise ValueError("Push observations differ")
                        observed = first
                    row.update(outcome, status="completed")
                except Exception as exc:
                    row.update(status="error", success=False, error_type=type(exc).__name__)
                row.update(seconds=time.perf_counter()-start, trace=traced.trace)
                out.write(json.dumps(row, ensure_ascii=True, allow_nan=False)+"\n")
                out.flush()
        return {"success": False, "first_block": None, "first_observation_sha256": observed, "inference_seconds": 0.0}
    try:
        bridge.run_thin, sys.argv = run, [old_argv[0], *forwarded]
        verified_openvla_nvidia.main()
    finally:
        bridge.run_thin, sys.argv = original, old_argv


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("capture", "s2", "replay"):
        raise SystemExit("Usage: push_agent {capture|s2|replay} [options]")
    mode, argv = sys.argv[1], sys.argv[2:]
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for name in ("project-root", "peer-project-root", "model", "output", "libero-source", "config-dir",
                 "output-dir", "capture-dir", "push-capture", "push-s2", "push-output"):
        p.add_argument("--"+name)
    for name in ("reserved-bytes", "gpu-index", "egl-index"):
        p.add_argument("--"+name, type=int)
    p.add_argument("--reserved-uuid", action="append", default=[])
    p.add_argument("--mode", choices=("oracle", "raw", "normalized"))
    p.add_argument("--execute", action="store_true")
    args, forwarded = p.parse_known_args(argv)
    if not args.execute:
        p.error("An authorized allocation is required")
    if mode == "capture":
        if forwarded: p.error("Unexpected capture arguments")
        capture(args)
    elif mode == "s2":
        if forwarded: p.error("Unexpected S2 arguments")
        s2(args)
    else:
        if not args.mode: p.error("A replay mode is required")
        replay(args, [*forwarded, "--libero-source", args.libero_source, "--output", args.output,
            "--project-root", args.project_root, "--peer-project-root", args.peer_project_root,
            "--reserved-bytes", str(args.reserved_bytes), "--gpu-index", str(args.gpu_index),
            "--egl-index", str(args.egl_index), "--execute",
            *sum((["--reserved-uuid", u] for u in args.reserved_uuid), [])])


if __name__ == "__main__":
    main()
