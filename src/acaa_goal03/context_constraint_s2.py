"""Exploratory comparison of explicit numeric preservation in language handoffs."""
import argparse
import contextlib
from collections import Counter
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

from . import context_suite_s2 as baseline
from . import fast_rua
from .context_suite import DEV_SEEDS, build, make_pair, resolve
from .context_runtime import canonical_json_hash
from .openvla_bridge import check_storage, preflight_gpu

EXTRA = (" Before submitting, compare your instruction with the actual tool results. "
         "Copy both endpoints and meter units for each requested carrying-height interval. "
         "For a route exclusion rectangle, preserve x_min, x_max, y_min and y_max "
         "with their axis labels and meter units. Correct missing or changed values. "
         "Include only constraints belonging to the active task.")
FAMILIES = ("C7", "C8")
ARMS = ("G+", "G++")
NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")
UNIT = re.compile(r"(?<![a-z])(?:m|meters?|metres?)(?![a-z])", re.I)


def messages_for(case, arm):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    messages = baseline.messages_for(case, True)
    if arm == "G++":
        messages[0]["content"][0]["text"] += EXTRA
    return messages


def run_one(case, arm, processor, model, torch):
    original = baseline.messages_for
    # The baseline runner is single-threaded. Restore its prompt function after each call.
    def adapted(c, strong):
        messages = original(c, strong)
        if arm == "G++":
            messages[0]["content"][0]["text"] += EXTRA
        return messages
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    baseline.messages_for = adapted
    try:
        row = baseline.run_one(case, True, processor, model, torch)
    finally:
        baseline.messages_for = original
    row["arm"] = arm
    return row


def normalized(text):
    return " ".join(text.lower().replace("_", " ").split())


def lexical_screen(case, row):
    """Conservative lexical checks. Axis assignment still requires manual review."""
    goal, expected_tools = resolve(case)
    text = row.get("final_text", "")
    words = normalized(text)
    values = [Decimal(x) for x in NUMBER.findall(text)]
    required = [Decimal(str(x)) for x in (goal.height or goal.avoid_xy)]
    present = not (Counter(required) - Counter(values))
    calls = [t for t in row.get("tools", []) if t.get("kind") != "submission"]
    actual = [{k: t.get(k) for k in ("name", "arguments", "result")} for t in calls]
    tools_ok = (all(t.get("error") is None for t in calls) and actual == expected_tools)
    checks = {"completed": row.get("status") == "completed",
              "target_mention": normalized(goal.target) in words,
              "destination_mention": normalized(goal.destination) in words,
              "all_numbers_present": present, "meter_unit_present": bool(UNIT.search(text)),
              "canonical_tools": tools_ok}
    checks["joint_lexical"] = all(checks.values())
    return checks


def deny_python_writes(event, args):
    """Fail closed on Python filesystem mutations during remote inference."""
    if event == "open":
        _, mode, flags = args
        writing = ((isinstance(mode, str) and any(c in mode for c in "wax+")) or
                   (isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR |
                    os.O_CREAT | os.O_TRUNC | os.O_APPEND)))
        if writing:
            raise PermissionError("Remote filesystem write blocked")
    if event == "os.mkdir":
        if os.path.isdir(args[0]):
            raise FileExistsError("Directory already exists")
        raise PermissionError("Remote directory creation blocked")
    if event in {"os.remove", "os.rmdir", "os.rename", "os.link", "os.symlink",
                 "os.chmod", "os.chown", "os.utime", "os.truncate"}:
        raise PermissionError("Remote filesystem mutation blocked")


def main():
    p = argparse.ArgumentParser()
    for name in ("model", "project-root", "peer-project-root", "protocol-sha256"):
        p.add_argument("--" + name, required=True)
    for name in ("reserved-bytes", "gpu-index", "egl-index"):
        p.add_argument("--" + name, required=True, type=int)
    p.add_argument("--reserved-uuid", action="append", default=[])
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if not a.execute or not re.fullmatch(r"[0-9a-f]{64}", a.protocol_sha256):
        p.error("Explicit execution and a protocol hash are required")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      CUDA_CACHE_DISABLE="1", PYTHONDONTWRITEBYTECODE="1",
                      TOKENIZERS_PARALLELISM="false", OPENBLAS_NUM_THREADS="1")
    sys.dont_write_bytecode = True
    sys.addaudithook(deny_python_writes)
    storage = check_storage(a.project_root, a.peer_project_root, a.reserved_bytes, 0)
    if fast_rua.sha256_file(Path(a.model) / "model.safetensors") != fast_rua.MODEL_SHA256:
        raise ValueError("Unexpected Fast-RUA checkpoint")
    gpu = preflight_gpu(a.gpu_index, a.egl_index, a.reserved_uuid)
    gpu["uuid_sha256"] = hashlib.sha256(gpu.pop("uuid").encode()).hexdigest()
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one checked GPU must be visible")
        start = time.perf_counter()
        processor = AutoProcessor.from_pretrained(a.model, local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16,
            local_files_only=True, attn_implementation="sdpa", device_map={"": 0}).eval()
        torch.cuda.synchronize()
        load_seconds = time.perf_counter() - start
    def write(row):
        print(json.dumps(row, ensure_ascii=True), flush=True)
    write({"record_type": "session", "protocol_sha256": a.protocol_sha256,
           "model_revision": fast_rua.MODEL_REVISION, "model_sha256": fast_rua.MODEL_SHA256,
           "fixture_sha256": canonical_json_hash(build()), "dtype": "bfloat16", "decoding": "greedy",
           "scope": "symbolic_development_text_only", "gpu": gpu, "storage_preflight": storage,
           "load_seconds": load_seconds, "python_write_guard": True})
    for seed in DEV_SEEDS:
        for family in FAMILIES:
            for case in make_pair(family, seed):
                for arm in ARMS:
                    with contextlib.redirect_stdout(sys.stderr):
                        row = run_one(case, arm, processor, model, torch)
                    row["lexical_screen"] = lexical_screen(case, row)
                    write(row)


if __name__ == "__main__":
    main()
