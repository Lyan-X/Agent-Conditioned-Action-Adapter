"""Controlled supplied-transcript language diagnostic on exposed historical images."""
import argparse
import contextlib
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from acaa_goal03.benchmark import make_case, semantic_check, structured_trace
from acaa_goal03.fast_rua import (MODEL_REVISION, MODEL_SHA256, initial_messages,
                                   parse_reply, sha256_file, text_message)

IMAGE_HASHES = (
    "db507aac6accf73d07b6c7bc08cd81d33b7c0beb6e033a5bfb5d7e6f4f5a0573",
    "9c9f453118e19995e6a698fc6ae4a4c1ef97533757d2b0749f2355806d6c2302",
    "af22d3168f9d29fecfea09b4dce471bf1b40e03e0028b84e7b776c6592bb267d",
    "8311eeb66a43cc34c831ced30b377656c1ba6e7a6d93131a8ef80d6ea00e7c20",
)

SUBMIT = {"type": "function", "function": {
    "name": "submit_instruction", "description": "Return the final robot instruction as text only.",
    "parameters": {"type": "object", "properties": {"text": {"type": "string"}},
                   "required": ["text"], "additionalProperties": False}}}


def select_gpu(index, reserved):
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,pci.bus_id,memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True)
    rows = [list(map(str.strip, row)) for row in csv.reader(output.splitlines())]
    row = next((r for r in rows if int(r[0]) == index), None)
    if row is None or "RTX 4090" not in row[2]:
        raise RuntimeError("Selected physical device is not an RTX 4090")
    _, uuid, name, pci, used, total, utilization = row
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"], text=True)
    if uuid in reserved or uuid in apps or int(used) > 256 or int(utilization) > 5:
        raise RuntimeError("Selected GPU is busy or reserved")
    private = {"index": index, "uuid": uuid, "pci": pci, "name": name,
               "memory_used_mib": int(used), "memory_total_mib": int(total),
               "utilization": int(utilization), "compute_processes": 0}
    print("GPU_PREFLIGHT " + json.dumps(private), file=sys.stderr, flush=True)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    return {"index": index, "name": name, "memory_used_mib": int(used),
            "utilization": int(utilization), "uuid_sha256": hashlib.sha256(uuid.encode()).hexdigest()}


def supplied_messages(case, image, strong):
    messages = initial_messages(case, image, strong, guided=False, submit_tool=True)
    messages[0]["content"][0]["text"] += (
        " The following lookup results are complete. Use them to submit the instruction.")
    _, _, trace = structured_trace(case)
    for row in trace:
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": row["name"], "arguments": row["arguments"]}}]})
        messages.append(text_message("tool", json.dumps(row["result"], sort_keys=True)))
    return messages, trace


def generate(case, image, strong, processor, model, torch):
    messages, trace = supplied_messages(case, image, strong)
    inputs = processor.apply_chat_template(messages, tools=[SUBMIT], tokenize=True,
        add_generation_prompt=True, return_dict=True, return_tensors="pt",
        enable_thinking=False).to("cuda:0")
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=192, do_sample=False)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    ids = output[0, inputs["input_ids"].shape[1]:]
    reply = processor.tokenizer.decode(ids, skip_special_tokens=False)
    status, final = "parse_error", ""
    try:
        calls = parse_reply(reply)
        if not calls:
            import re
            final = re.sub(r"<\|(?:im_end|endoftext|eot_id)\|>", "", reply).strip()
            status = "truncated" if ids.shape[0] >= 192 else "completed"
        elif len(calls) == 1 and calls[0][0] == "submit_instruction":
            args = calls[0][1]
            if set(args) == {"text"} and isinstance(args["text"], str) and args["text"].strip():
                status, final = "completed", args["text"]
    except ValueError:
        pass
    return {"record_type": "generation", "case": case.key, "family": case.family,
            "layout": case.layout, "variant": case.variant, "arm": "S+" if strong else "S",
            "status": status, "final_text": final, "supplied_lookups": trace,
            "generated": [{"text": reply, "input_tokens": int(inputs["input_ids"].shape[1]),
                           "output_tokens": int(ids.shape[0])}],
            "semantic_screen": semantic_check(final, case) if final else {"status": "review"},
            "model_seconds": seconds}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", action="append", required=True)
    parser.add_argument("--gpu-index", required=True, type=int)
    parser.add_argument("--reserved-uuid", action="append", default=[])
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute or len(args.image) != 4:
        parser.error("An authorized execution and four ordered historical images are required")
    if tuple(sha256_file(p) for p in args.image) != IMAGE_HASHES:
        raise ValueError("Historical image fingerprint mismatch")
    if sha256_file(Path(args.model) / "model.safetensors") != MODEL_SHA256:
        raise ValueError("Fast-RUA checkpoint fingerprint mismatch")
    sys.dont_write_bytecode = True
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_CACHE_DISABLE="1",
                      TOKENIZERS_PARALLELISM="false")
    gpu = select_gpu(args.gpu_index, args.reserved_uuid)
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        from PIL import Image
        from transformers import AutoModelForImageTextToText, AutoProcessor
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one checked GPU must be visible")
        start = time.perf_counter()
        processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16,
            local_files_only=True, attn_implementation="sdpa", device_map={"": 0}).eval()
        torch.cuda.synchronize()
        load_seconds = time.perf_counter() - start
    print(json.dumps({"record_type": "session", "model_revision": MODEL_REVISION,
        "model_sha256": MODEL_SHA256, "dtype": "bfloat16", "decoding": "greedy",
        "scope": "supplied transcript, historical images only", "gpu": gpu,
        "image_sha256_list": IMAGE_HASHES, "load_seconds": load_seconds}), flush=True)
    for index, path in enumerate(args.image):
        with Image.open(path) as source:
            image = source.convert("RGB")
        for family in ("C1", "C3"):
            for variant in (0, 1):
                case = make_case(family, index, variant)
                for strong in (False, True):
                    with contextlib.redirect_stdout(sys.stderr):
                        result = generate(case, image, strong, processor, model, torch)
                    result["image_sha256"] = IMAGE_HASHES[index]
                    print(json.dumps(result, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
