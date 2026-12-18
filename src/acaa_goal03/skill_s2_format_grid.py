"""Development-only test of tool-ID remapping with fixed real camera frames."""
import argparse
import base64
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

from acaa_goal03 import fast_rua
from acaa_goal03.fast_rua import MODEL_REVISION, MODEL_SHA256, sha256_file
from acaa_goal03.openvla_bridge import check_storage, preflight_gpu
from acaa_goal03.skill_contexts import FIXTURE_SEED, SPECS, make_skill_case, reference

FORMAT_HINT = 'Use the following tool-call format. For example, the first lookup is\n<tool_call><function=lookup_order><parameter=order_id>current</parameter></function></tool_call>\nWrite the actual registered tool name after function=. Do not use the literal\nname function. Use lookup_product and lookup_destination with the identifiers\nreturned by lookup_order. Submit the final instruction with submit_instruction.'


def run_format_case(case, strong, image, processor, model, torch):
    original = fast_rua.initial_messages
    def with_format(*args, **kwargs):
        messages = original(*args, **kwargs)
        messages[0]["content"][0]["text"] += "\n" + FORMAT_HINT
        return messages
    fast_rua.initial_messages = with_format
    try:
        return fast_rua.run_case(case, strong, image, processor, model, torch, guided=True, submit_tool=True)
    finally:
        fast_rua.initial_messages = original


SEEDS = (3300461, 3300462, 3300463, 3300464)
CAPTURE_DATA = None


def linked_trace(row, case):
    """Check argument propagation as well as tool order and successful completion."""
    tools = row.get("tools", [])
    if row.get("status") != "completed" or any(t.get("error") for t in tools):
        return False
    calls = [t for t in tools if t.get("kind") != "submission"]
    if [t.get("name") for t in calls] != ["lookup_order", "lookup_product", "lookup_destination"]:
        return False
    order = case.dispatch("lookup_order", {"order_id": "current"})
    expected = [("lookup_order", {"order_id": "current"}),
                ("lookup_product", {"product_id": order["product_id"]}),
                ("lookup_destination", {"destination_id": order["destination_id"]})]
    for call, (name, args) in zip(calls, expected):
        if call.get("arguments") != args or call.get("result") != case.dispatch(name, args):
            return False
    return True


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
    if not CAPTURE_DATA or set(CAPTURE_DATA) != set(SPECS):
        raise ValueError("Missing fixed camera frames")
    from PIL import Image
    images, hashes = {}, {}
    for skill, record in CAPTURE_DATA.items():
        raw = base64.b64decode(record["png"], validate=True)
        hashes[skill] = hashlib.sha256(raw).hexdigest()
        if hashes[skill] != record["sha256"]:
            raise ValueError("Image integrity failure")
        with Image.open(io.BytesIO(raw)) as image:
            images[skill] = image.convert("RGB")
    storage = check_storage(a.project_root, a.peer_project_root, a.reserved_bytes, 0)
    if sha256_file(Path(a.model) / "model.safetensors") != MODEL_SHA256:
        raise ValueError("Unexpected model checkpoint")
    gpu = preflight_gpu(a.gpu_index, a.egl_index, a.reserved_uuid)
    gpu["uuid_sha256"] = hashlib.sha256(gpu.pop("uuid").encode()).hexdigest()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_CACHE_DISABLE="1",
                      TOKENIZERS_PARALLELISM="false", OPENBLAS_NUM_THREADS="1")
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

    write({"record_type": "session", "scope": "fixed-image tool-format guidance intervention",
           "model_revision": MODEL_REVISION, "model_sha256": MODEL_SHA256,
           "dtype": "bfloat16", "decoding": "greedy", "seeds": list(SEEDS),
           "image_sha256": hashes, "gpu": gpu, "storage_preflight": storage,
           "load_seconds": load_seconds, "guided": True, "submission_tool": True, "condition": "format_hint"})
    for seed in SEEDS:
        for skill in SPECS:
            for variant in (0, 1):
                case = make_skill_case(skill, "C3", variant, seed=seed)
                for strong in (False, True):
                    with contextlib.redirect_stdout(sys.stderr):
                        row = run_format_case(case, strong, images[skill], processor, model, torch)
                    row.update(record_type="generation", condition="format_hint", context_seed=seed, skill=skill,
                               image_sha256=hashes[skill], reference=reference(skill, variant),
                               linked_trace=linked_trace(row, case))
                    write(row)


if __name__ == "__main__":
    main()
