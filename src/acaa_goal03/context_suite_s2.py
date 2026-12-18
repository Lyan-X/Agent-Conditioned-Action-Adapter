"""Real Fast-RUA language and tool diagnostic on symbolic development tasks."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

from . import fast_rua
from .context_runtime import canonical_json_hash
from .context_suite import DEV_SEEDS, FAMILIES, TOOL_KEYS, build, make_pair
from .openvla_bridge import check_storage, preflight_gpu

DESCRIPTIONS = {
    "lookup_order": "Return the active order record. Use order_id current.",
    "lookup_product": "Return the object identity for a product ID.",
    "lookup_destination": "Return the destination identity for a destination ID.",
    "lookup_rule": "Resolve a rule ID to product and destination IDs.",
    "lookup_route": "Return the route exclusion rectangle in meters as x_min, x_max, y_min, y_max.",
}
SUBMIT = {"type": "function", "function": {
    "name": "submit_instruction", "description": "Return the final natural-language instruction.",
    "parameters": {"type": "object", "properties": {"text": {"type": "string"}},
                   "required": ["text"], "additionalProperties": False}}}


def schema(name):
    key = TOOL_KEYS[name]
    return {"type": "function", "function": {"name": name, "description": DESCRIPTIONS[name],
        "parameters": {"type": "object", "properties": {key: {"type": "string"}},
                       "required": [key], "additionalProperties": False}}}


def messages_for(case, strong):
    prompt = ("You are a robot-use agent. Use the registered tools when needed. "
              "Return a complete natural-language instruction, preserving any requested height interval "
              "or route exclusion rectangle in meters. Do not output motor commands. "
              "Call submit_instruction with the complete instruction when ready.")
    if strong:
        prompt += (" Preserve the target, destination, order, all process constraints, "
                   "and the latest valid user corrections. Check that nothing is omitted.")
    messages = [fast_rua.text_message("system", prompt)]
    messages += [fast_rua.text_message(r["role"], r["text"]) for r in case["history"]]
    scene = case["scene"]
    visible = ("Available objects: " + ", ".join(scene["objects"]) + ". Destinations: " +
               ", ".join(scene["destinations"]) + ". Coordinates use the table frame in meters. ")
    messages.append(fast_rua.text_message("user", visible + case["final_instruction"]))
    return messages


def dispatch(case, name, arguments):
    if name not in TOOL_KEYS or not case["tables"][name]:
        raise ValueError("Unregistered tool")
    key = TOOL_KEYS[name]
    if not isinstance(arguments, dict) or set(arguments) != {key} or not isinstance(arguments[key], str):
        raise ValueError("Invalid arguments")
    if arguments[key] not in case["tables"][name]:
        raise ValueError("Unknown key")
    return case["tables"][name][arguments[key]]


def run_one(case, strong, processor, model, torch):
    messages = messages_for(case, strong)
    prompt_hash = canonical_json_hash(messages)
    schemas = [schema(name) for name in TOOL_KEYS if case["tables"][name]] + [SUBMIT]
    generated, trace = [], []
    model_seconds = tool_seconds = 0.0
    status, final = "turn_limit", ""
    for _ in range(5):
        inputs = processor.apply_chat_template(messages, tools=schemas, tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors="pt",
            enable_thinking=False).to("cuda:0")
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=192, do_sample=False)
        torch.cuda.synchronize()
        model_seconds += time.perf_counter() - start
        ids = output[0, inputs["input_ids"].shape[1]:]
        reply = processor.tokenizer.decode(ids, skip_special_tokens=False)
        generated.append({"text": reply, "input_tokens": int(inputs["input_ids"].shape[1]),
                          "output_tokens": int(ids.shape[0])})
        try:
            calls = fast_rua.parse_reply(reply)
        except ValueError as exc:
            status = "parse_error"
            trace.append({"error": str(exc)})
            break
        if not calls:
            final = re.sub(r"<[|](?:im_end|endoftext|eot_id)[|]>", "", reply).strip()
            status = "truncated" if ids.shape[0] >= 192 else "completed"
            break
        if len(calls) == 1 and calls[0][0] == "submit_instruction":
            args = calls[0][1]
            if set(args) == {"text"} and isinstance(args["text"], str) and args["text"].strip():
                final, status = args["text"], "completed"
                trace.append({"name": "submit_instruction", "arguments": args, "result": {"accepted": True},
                              "error": None, "kind": "submission"})
                break
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls]})
        for name, args in calls:
            start = time.perf_counter()
            try:
                result, error = dispatch(case, name, args), None
            except ValueError as exc:
                result, error = {"error": str(exc)}, str(exc)
            tool_seconds += time.perf_counter() - start
            trace.append({"name": name, "arguments": args, "result": result, "error": error})
            messages.append(fast_rua.text_message("tool", json.dumps(result, sort_keys=True)))
    return {"record_type": "generation", "family": case["family"], "seed": case["seed"],
            "variant": case["variant"], "arm": "G+" if strong else "G", "status": status,
            "final_text": final, "generated": generated, "tools": trace,
            "prompt_sha256": prompt_hash, "case_sha256": canonical_json_hash(case),
            "model_seconds": model_seconds, "tool_seconds": tool_seconds}


def main():
    p = argparse.ArgumentParser()
    for name in ("model", "project-root", "peer-project-root"):
        p.add_argument("--" + name, required=True)
    for name in ("reserved-bytes", "gpu-index", "egl-index"):
        p.add_argument("--" + name, type=int, required=True)
    p.add_argument("--reserved-uuid", action="append", default=[])
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if not a.execute:
        p.error("An authorized single-GPU run requires --execute")
    storage = check_storage(a.project_root, a.peer_project_root, a.reserved_bytes, 0)
    if fast_rua.sha256_file(Path(a.model) / "model.safetensors") != fast_rua.MODEL_SHA256:
        raise ValueError("Unexpected Fast-RUA checkpoint")
    gpu = preflight_gpu(a.gpu_index, a.egl_index, a.reserved_uuid)
    gpu["uuid_sha256"] = hashlib.sha256(gpu.pop("uuid").encode()).hexdigest()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_CACHE_DISABLE="1",
                      PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false", OPENBLAS_NUM_THREADS="1")
    sys.dont_write_bytecode = True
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
    write({"record_type": "session", "model_revision": fast_rua.MODEL_REVISION,
           "model_sha256": fast_rua.MODEL_SHA256, "fixture_sha256": canonical_json_hash(build()),
           "seed": DEV_SEEDS[0], "dtype": "bfloat16", "decoding": "greedy", "gpu": gpu,
           "storage_preflight": storage, "load_seconds": load_seconds, "modality": "symbolic text only"})
    for family in FAMILIES:
        for case in make_pair(family, DEV_SEEDS[0]):
            for strong in (False, True):
                with contextlib.redirect_stdout(sys.stderr):
                    result = run_one(case, strong, processor, model, torch)
                write(result)


if __name__ == "__main__":
    main()
