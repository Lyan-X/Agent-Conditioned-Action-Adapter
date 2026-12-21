"""One-layout drawer pilot using real Fast-RUA language and OpenVLA-OFT.

This is a development diagnostic on the already exposed Goal task 0, state 0.
Only the first state is decoded from the pinned official archive.
"""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time
import zipfile

from . import fast_rua, nvidia_egl, openvla_bridge as bridge, openvla_bridge_guarded as guard
from . import verified_openvla_nvidia
from .context_runtime import canonical_json_hash
LEVELS = ("middle", "top")
GOALS = tuple(["open", "wooden_cabinet_1_" + level + "_region"] for level in LEVELS)


def drawer_text(level):
    if level not in LEVELS:
        raise ValueError("Unknown drawer")
    return "open the " + level + " drawer of the cabinet"
from .paired_sim import run_exclusive
from .skill_contexts import make_skill_case

GOAL_STATE_DIM = 79
GOAL_HEADER = "ab2d10701a62acf8609ab48278c4ef2fe697e2ace1ed6c0f7f62a11fc3b44186"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def first_goal_state(path):
    import numpy as np
    with zipfile.ZipFile(path) as z:
        info = z.getinfo("archive/data.pkl")
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError("Unexpected state archive compression")
        with z.open(info) as stream:
            if sha(stream.read(188)) != GOAL_HEADER:
                raise ValueError("Unexpected Goal state header")
            marker = stream.read(5)
            if len(marker) != 5 or marker[:1] != b"X":
                raise ValueError("Unexpected state payload")
            size = struct.unpack("<I", marker[1:])[0]
            if not 50 * GOAL_STATE_DIM * 8 <= size <= 2 * 50 * GOAL_STATE_DIM * 8:
                raise ValueError("Unexpected state size")
            result = bytearray()
            while len(result) < GOAL_STATE_DIM * 8:
                b = stream.read(1)
                if len(b) != 1:
                    raise ValueError("Truncated state")
                n = b[0]
                if n < 128:
                    result.append(n)
                elif n in (0xC2, 0xC3):
                    tail = stream.read(1)
                    if len(tail) != 1 or not 0x80 <= tail[0] <= 0xBF:
                        raise ValueError("Invalid state encoding")
                    result.append(((n & 0x1F) << 6) | (tail[0] & 0x3F))
                else:
                    raise ValueError("Invalid state byte")
    return np.frombuffer(bytes(result), dtype="<f8").copy()


def validate_capture(capture):
    if (capture.get("schema") != "goal03-drawer-agent-v1" or
            capture.get("libero_commit") != bridge.LIBERO_COMMIT or
            (capture.get("task_id"), capture.get("state_id")) != (0, 0) or
            capture.get("file") != "drawer.png" or capture.get("stabilization_steps") != 10):
        raise ValueError("Unexpected drawer capture")
    for key in ("initial_state_sha256", "rgb_sha256", "image_sha256", "bddl_sha256"):
        value = capture.get(key, "")
        if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("Invalid capture hash")
    return capture


def capture(args):
    source = Path(args.libero_source).resolve(strict=True)
    project, config, output = (Path(x).resolve() for x in
                               (args.project_root, args.config_dir, args.output_dir))
    if any(project not in p.parents or p.exists() for p in (config, output)) or config == output:
        raise ValueError("Fresh project-owned paths required")
    if bridge.git_head(source) != bridge.LIBERO_COMMIT:
        raise ValueError("Unpinned LIBERO")
    guard.check_storage(project, args.peer_project_root, args.reserved_bytes, 128 * 1024**2)
    with nvidia_egl.nvidia_mapping(bridge):
        bridge.preflight_gpu(args.gpu_index, args.egl_index, args.reserved_uuid)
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
        task = benchmark.get_benchmark_dict()["libero_goal"]().get_task(0)
        if task.language.strip().lower() != drawer_text("middle"):
            raise ValueError("Unexpected official drawer task")
        bddl = base / "bddl_files" / task.problem_folder / task.bddl_file
        state = first_goal_state(base / "init_files" / task.problem_folder / task.init_states_file)
        if sha(state.tobytes()) != "5a8f40221c0b59dfaa1061b36a49d4b10b0b47ffb82a1ac0b10080a2aa466ec4":
            raise ValueError("Unexpected official drawer state fingerprint")
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
        try:
            env.seed(0)
            env.reset()
            obs = env.set_init_state(state)
            for _ in range(10):
                obs, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                if done:
                    raise ValueError("Drawer terminated during stabilization")
            rgb = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            if rgb.shape != (256, 256, 3) or rgb.dtype != np.uint8:
                raise ValueError("Unexpected drawer image")
            with (output / "drawer.png").open("xb") as f:
                Image.fromarray(rgb).save(f, format="PNG")
            row = {"schema": "goal03-drawer-agent-v1", "libero_commit": bridge.LIBERO_COMMIT,
                "task_id": 0, "state_id": 0, "file": "drawer.png", "stabilization_steps": 10,
                "instruction": task.language, "initial_state_sha256": sha(state.tobytes()),
                "rgb_sha256": sha(rgb.tobytes()), "image_sha256": sha((output / "drawer.png").read_bytes()),
                "bddl_sha256": sha(bddl.read_bytes())}
            validate_capture(row)
            with (output / "capture.json").open("x", encoding="utf8") as f:
                json.dump(row, f, indent=2, sort_keys=True)
        finally:
            env.close()


def load_capture(directory):
    from PIL import Image
    directory = Path(directory).resolve(strict=True)
    row = validate_capture(json.loads((directory / "capture.json").read_text(encoding="utf8")))
    image_path = directory / row["file"]
    if sha(image_path.read_bytes()) != row["image_sha256"]:
        raise ValueError("Drawer PNG changed")
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    if image.size != (256, 256) or sha(image.tobytes()) != row["rgb_sha256"]:
        raise ValueError("Drawer RGB changed")
    return row, image


def s2(args):
    capture_row, image = load_capture(args.capture_dir)
    output, root = Path(args.output).resolve(), Path(args.project_root).resolve()
    if root not in output.parents or output.exists():
        raise ValueError("Fresh project-owned output required")
    storage = guard.check_storage(root, args.peer_project_root, args.reserved_bytes, 16 * 1024**2)
    if fast_rua.sha256_file(Path(args.model) / "model.safetensors") != fast_rua.MODEL_SHA256:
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
                raise RuntimeError("Exactly one checked GPU is required")
            start = time.perf_counter()
            processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
            model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16,
                local_files_only=True, attn_implementation="sdpa", device_map={"": 0}).eval()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        with output.open("x", encoding="utf8") as out:
            def write(row):
                out.write(json.dumps(row, ensure_ascii=True) + "\n")
                out.flush()
            write({"record_type": "session", "model_revision": fast_rua.MODEL_REVISION,
                "model_sha256": fast_rua.MODEL_SHA256, "dtype": "bfloat16", "decoding": "greedy",
                "tool_scaffold": "prompt_guided_drawer", "submission_tool": True,
                "manifest_sha256": canonical_json_hash(capture_row), "gpu": gpu,
                "storage_preflight": storage, "load_seconds": elapsed})
            for family in ("C1", "C3", "C5"):
                for variant in (0, 1):
                    case = make_skill_case("drawer", family, variant)
                    with contextlib.redirect_stdout(sys.stderr):
                        result = fast_rua.run_case(case, True, image, processor, model, torch,
                                                   guided=True, submit_tool=True)
                    write(dict(result, record_type="generation", image_sha256=capture_row["image_sha256"]))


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
                raise ValueError("Drawer replay RGB differs from S2 capture")
        return result


def normalize_instruction(text):
    """Normalize casing and terminal punctuation for simple drawer commands."""
    import re
    if not isinstance(text, str):
        raise ValueError("Expected generated text")
    clean = " ".join(text.split())
    if re.fullmatch(r"open the (?:middle|top) drawer of the (?:wooden )?cabinet[.!?]?", clean, re.I):
        return clean.lower().rstrip(".!?")
    return text

def replay(args, forwarded):
    capture_row, _ = load_capture(args.drawer_capture)
    records = [json.loads(s) for s in Path(args.drawer_s2).read_text(encoding="utf8").splitlines() if s.strip()]
    if (len(records) != 7 or records[0].get("tool_scaffold") != "prompt_guided_drawer" or
            records[0].get("model_revision") != fast_rua.MODEL_REVISION or
            records[0].get("model_sha256") != fast_rua.MODEL_SHA256 or
            records[0].get("manifest_sha256") != canonical_json_hash(capture_row)):
        raise ValueError("Unexpected drawer S2 session")
    generations = {(r["family"], r["variant"]): r for r in records[1:]}
    if set(generations) != {(f, v) for f in ("C1", "C3", "C5") for v in (0, 1)}:
        raise ValueError("Incomplete drawer generations")
    if any(r.get("image_sha256") != capture_row["image_sha256"] or r.get("arm") != "G+"
           for r in generations.values()):
        raise ValueError("Drawer generation provenance mismatch")
    output = Path(args.drawer_output).resolve()
    root = Path(args.project_root).resolve()
    if root not in output.parents or output.exists():
        raise ValueError("Fresh project-owned output required")
    original, old_argv = bridge.run_thin, sys.argv
    called = False
    def run(cfg, env, state, text, prepare, infer, process, dummy, max_steps):
        nonlocal called
        if called or text.strip().lower() != drawer_text("middle") or sha(state.tobytes()) != capture_row["initial_state_sha256"]:
            raise ValueError("Unexpected drawer task or state")
        called = True
        base = env.env if isinstance(env, bridge.TraceEnv) else env
        observed = None
        with output.open("x", encoding="utf8") as out:
            for family in ("C1", "C3", "C5"):
                for variant in (0, 1):
                    gen = generations[family, variant]
                    instruction = gen.get("final_text") if gen.get("status") == "completed" else ""
                    policy_text = normalize_instruction(instruction) if args.normalize else instruction
                    traced = MatchingTrace(base, capture_row["rgb_sha256"])
                    row = {"type": "drawer_agent_episode", "family": family, "variant": variant,
                           "text": instruction, "s2_status": gen.get("status")}
                    if args.normalize:
                        row["policy_text"] = policy_text
                    start = time.perf_counter()
                    try:
                        outcome = run_exclusive(cfg, traced, state, policy_text, GOALS[variant], GOALS[1-variant],
                            prepare, infer, process, dummy, max_steps, evaluate=base.env._eval_predicate)
                        first = outcome.get("first_observation_sha256")
                        if first is not None:
                            if observed is not None and first != observed:
                                raise ValueError("Drawer observations differ")
                            observed = first
                        row.update(outcome, status="completed")
                    except Exception as exc:
                        row.update(status="error", success=False, error_type=type(exc).__name__)
                    row.update(seconds=time.perf_counter()-start, trace=traced.trace)
                    out.write(json.dumps(row, ensure_ascii=True, allow_nan=False) + "\n")
                    out.flush()
        return {"success": False, "first_block": None, "first_observation_sha256": observed,
                "inference_seconds": 0.0}
    try:
        bridge.run_thin, sys.argv = run, [old_argv[0], *forwarded]
        verified_openvla_nvidia.main()
    finally:
        bridge.run_thin, sys.argv = original, old_argv


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("capture", "s2", "replay"):
        raise SystemExit("Usage: drawer_agent {capture|s2|replay} [options]")
    mode, argv = sys.argv[1], sys.argv[2:]
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for name in ("project-root", "peer-project-root", "model", "output", "libero-source", "config-dir",
                 "output-dir", "capture-dir", "drawer-capture", "drawer-s2", "drawer-output"):
        p.add_argument("--" + name)
    for name in ("reserved-bytes", "gpu-index", "egl-index"):
        p.add_argument("--" + name, type=int)
    p.add_argument("--reserved-uuid", action="append", default=[])
    p.add_argument("--normalize", action="store_true")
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
        replay(args, [*forwarded, "--libero-source", args.libero_source, "--output", args.output,
                     "--project-root", args.project_root, "--peer-project-root", args.peer_project_root,
                     "--reserved-bytes", str(args.reserved_bytes), "--gpu-index", str(args.gpu_index),
                     "--egl-index", str(args.egl_index), "--execute",
                     *sum((["--reserved-uuid", u] for u in args.reserved_uuid), [])])


if __name__ == "__main__":
    main()
