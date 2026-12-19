"""One additional language review pass over fixed, previously generated drafts."""
import argparse
import contextlib
import hashlib
import json
import os
import re
import sys
import time

from . import fast_rua
from .context_constraint_s2 import deny_python_writes
from .context_runtime import canonical_json_hash
from .openvla_bridge import check_storage, preflight_gpu

CASES = None
PROMPT = None


def main():
    p = argparse.ArgumentParser()
    for name in ("model", "project-root", "peer-project-root", "protocol-sha256"):
        p.add_argument("--" + name, required=True)
    for name in ("reserved-bytes", "gpu-index", "egl-index"):
        p.add_argument("--" + name, type=int, required=True)
    p.add_argument("--reserved-uuid", action="append", default=[])
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if not a.execute or not re.fullmatch(r"[0-9a-f]{64}", a.protocol_sha256) or CASES is None:
        p.error("Explicit execution and a locked payload are required")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      CUDA_CACHE_DISABLE="1", PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false",
                      OPENBLAS_NUM_THREADS="1", WANDB_DISABLED="true")
    sys.dont_write_bytecode = True
    sys.addaudithook(deny_python_writes)
    storage = check_storage(a.project_root, a.peer_project_root, a.reserved_bytes, 0)
    from pathlib import Path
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
        model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, local_files_only=True,
                  attn_implementation="sdpa", device_map={"": 0}).eval()
        torch.cuda.synchronize()
        load_seconds = time.perf_counter() - start
    def write(row):
        print(json.dumps(row, ensure_ascii=True), flush=True)
    write({"record_type": "session", "protocol_sha256": a.protocol_sha256,
           "model_revision": fast_rua.MODEL_REVISION, "model_sha256": fast_rua.MODEL_SHA256,
           "payload_sha256": canonical_json_hash(CASES), "dtype": "bfloat16", "decoding": "greedy",
           "scope": "one additional language review of observed symbolic drafts", "gpu": gpu,
           "storage_preflight": storage, "load_seconds": load_seconds})
    for case in CASES:
        messages = case["messages"]
        with contextlib.redirect_stdout(sys.stderr):
            inputs = processor.apply_chat_template(messages, tools=case["schemas"], tokenize=True, add_generation_prompt=True,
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
        write({"record_type": "generation", "key": case["key"], "status": status,
               "text": text, "raw_reply": reply, "prompt_sha256": canonical_json_hash(messages),
               "input_tokens": int(inputs["input_ids"].shape[1]), "output_tokens": int(ids.shape[0]),
               "model_seconds": seconds})
    write({"record_type": "session_end", "count": len(CASES)})
