"""Development-only symbolic stress cases and language review."""
import argparse
import contextlib
import copy
from decimal import Decimal
import hashlib
import json
import os
import re
import sys
import time

from . import context_constraint_s2 as constraint, context_suite_s2 as suite, fast_rua
from .context_runtime import canonical_json_hash
from .context_suite import DEV_SEEDS, make_pair
from .openvla_bridge import check_storage, preflight_gpu

CASES = SYSTEM = REVIEW = None

HEIGHTS = (
    ((0.10, 0.14), (0.18, 0.21)), ((0.14, 0.19), (0.23, 0.27)),
    ((0.08, 0.11), (0.20, 0.25)), ((0.13, 0.17), (0.24, 0.29)),
)
BOXES = (
    ((-0.26, -0.12, -0.16, -0.04), (0.04, 0.16, 0.02, 0.18)),
    ((-0.20, -0.07, 0.03, 0.17), (0.10, 0.24, -0.18, -0.03)),
    ((-0.24, -0.10, -0.03, 0.12), (0.02, 0.16, -0.14, -0.02)),
    ((-0.17, -0.04, -0.19, -0.06), (0.08, 0.21, 0.05, 0.19)),
)


def make_cases():
    """Construct new symbolic values without opening any physical scene."""
    cases = []
    for family in ("C7", "C8"):
        for i, seed in enumerate(DEV_SEEDS):
            for v, original in enumerate(make_pair(family, seed)):
                case = copy.deepcopy(original)
                case["seed"] = 91001 + i
                case["scene"]["layout_seed"] = 91001 + i
                target = ("red_cup", "blue_cup")[(i + v) % 2]
                dest = ("left_tray", "right_tray")[(i // 2 + v) % 2]
                if family == "C7":
                    bounds = list(HEIGHTS[i][v])
                    case["final_instruction"] = "Move the assigned cup to the assigned tray at the ordered carrying height."
                    case["tables"]["lookup_order"]["current"] = {"target": target, "destination": dest, "height": bounds}
                    case["goal"] = {"target": target, "destination": dest, "height": bounds, "avoid_xy": []}
                else:
                    bounds = list(BOXES[i][v])
                    case["history"][0]["text"] = "Move %s to %s using route %s." % (target, dest, ("A", "B")[v])
                    case["tables"]["lookup_route"] = {"A": {"avoid_xy": list(BOXES[i][0])},
                                                    "B": {"avoid_xy": list(BOXES[i][1])}}
                    case["goal"] = {"target": target, "destination": dest, "height": [], "avoid_xy": bounds}
                cases.append(case)
    return cases


def review_messages(case, original, system, request):
    if original["status"] != "completed":
        return None
    messages = constraint.messages_for(case, "G++")
    for generation in original["generated"][:-1]:
        calls = fast_rua.parse_reply(generation["text"])
        if not calls or any(n == "submit_instruction" for n, _ in calls):
            raise ValueError("Unexpected original trace")
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls]})
        for name, args in calls:
            try:
                result = suite.dispatch(case, name, args)
            except ValueError as exc:
                result = {"error": str(exc)}
            messages.append(fast_rua.text_message("tool", json.dumps(result, sort_keys=True)))
    if not any(t.get("error") is None and t.get("name") != "submit_instruction" for t in original["tools"]):
        return None
    messages[0] = fast_rua.text_message("system", system)
    messages.append(fast_rua.text_message("assistant", original["final_text"]))
    messages.append(fast_rua.text_message("user", request))
    return messages


def review_once(case, original, processor, model, torch):
    messages = review_messages(case, original, SYSTEM, REVIEW)
    if messages is None:
        return {"status": "unavailable", "text": "", "model_seconds": 0}
    schemas = [suite.schema(n) for n in suite.TOOL_KEYS if case["tables"][n]] + [suite.SUBMIT]
    inputs = processor.apply_chat_template(messages, tools=schemas, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt", enable_thinking=False).to("cuda:0")
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=192, do_sample=False)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    ids = output[0, inputs["input_ids"].shape[1]:]
    reply = processor.tokenizer.decode(ids, skip_special_tokens=False)
    text, status = "", "unexpected_tool_call"
    try:
        calls = fast_rua.parse_reply(reply)
        if not calls:
            text = re.sub(r"<[|](?:im_end|endoftext|eot_id)[|]>", "", reply).strip()
            status = "truncated" if ids.shape[0] >= 192 else "completed"
        elif len(calls) == 1 and calls[0][0] == "submit_instruction":
            args = calls[0][1]
            if set(args) == {"text"} and isinstance(args["text"], str):
                text, status = args["text"], "submitted"
    except ValueError:
        status = "parse_error"
    return {"status": status, "text": text, "raw_reply": reply, "model_seconds": seconds,
            "input_tokens": int(inputs["input_ids"].shape[1]), "output_tokens": int(ids.shape[0]),
            "prompt_sha256": canonical_json_hash(messages)}


def main():
    p = argparse.ArgumentParser()
    for n in ("model", "project-root", "peer-project-root", "protocol-sha256"):
        p.add_argument("--" + n, required=True)
    for n in ("reserved-bytes", "gpu-index", "egl-index"):
        p.add_argument("--" + n, type=int, required=True)
    p.add_argument("--reserved-uuid", action="append", default=[])
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if not a.execute or CASES is None or not re.fullmatch(r"[0-9a-f]{64}", a.protocol_sha256):
        p.error("Explicit execution and locked cases are required")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      CUDA_CACHE_DISABLE="1", PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false",
                      OPENBLAS_NUM_THREADS="1", WANDB_DISABLED="true")
    sys.dont_write_bytecode = True
    sys.addaudithook(constraint.deny_python_writes)
    storage = check_storage(a.project_root, a.peer_project_root, a.reserved_bytes, 0)
    from pathlib import Path
    if fast_rua.sha256_file(Path(a.model) / "model.safetensors") != fast_rua.MODEL_SHA256:
        raise ValueError("Unexpected model")
    gpu = preflight_gpu(a.gpu_index, a.egl_index, a.reserved_uuid)
    gpu["uuid_sha256"] = hashlib.sha256(gpu.pop("uuid").encode()).hexdigest()
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one checked GPU required")
        start = time.perf_counter()
        processor = AutoProcessor.from_pretrained(a.model, local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, local_files_only=True,
                    attn_implementation="sdpa", device_map={"": 0}).eval()
        torch.cuda.synchronize()
        load_seconds = time.perf_counter() - start
    def write(row):
        print(json.dumps(row, ensure_ascii=True), flush=True)
    write({"record_type": "session", "protocol_sha256": a.protocol_sha256,
           "payload_sha256": canonical_json_hash(CASES), "model_revision": fast_rua.MODEL_REVISION,
           "model_sha256": fast_rua.MODEL_SHA256, "gpu": gpu, "storage_preflight": storage,
           "load_seconds": load_seconds, "dtype": "bfloat16", "decoding": "greedy"})
    for case in CASES:
        with contextlib.redirect_stdout(sys.stderr):
            original = constraint.run_one(case, "G++", processor, model, torch)
            try:
                review = review_once(case, original, processor, model, torch)
            except ValueError as exc:
                review = {"status": "review_error", "error_type": type(exc).__name__, "text": "", "model_seconds": 0}
        write({"record_type": "generation", "key": [case["family"], case["seed"], case["variant"]],
               "case_sha256": canonical_json_hash(case), "original": original, "review": review})
    write({"record_type": "session_end", "count": len(CASES)})
