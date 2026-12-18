"""Generate constraint-preserving S2 instructions for the fixed standard frames."""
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

from . import fast_rua
from .context_runtime import canonical_json_hash
from .openvla_bridge import check_storage, preflight_gpu
from .standard_language import STANDARD_KEYS, case_for, digest, validate_capture

CAPTURE_DATA = None


def decode_capture(payload):
    if not payload:
        raise ValueError("Missing capture payload")
    manifest = payload["manifest"]
    rows = validate_capture(manifest)
    from PIL import Image
    images = {}
    for key, row in rows.items():
        data = base64.b64decode(payload["images"][row["file"]], validate=True)
        if digest(data) != row["image_sha256"]:
            raise ValueError("PNG hash mismatch")
        with Image.open(io.BytesIO(data)) as img:
            image = img.convert("RGB")
        if image.size != (256, 256) or digest(image.tobytes()) != row["rgb_sha256"]:
            raise ValueError("RGB hash mismatch")
        images[key] = image
    return manifest, rows, images


def main():
    parser = argparse.ArgumentParser()
    for name in ("model", "project-root", "peer-project-root"):
        parser.add_argument("--" + name, required=True)
    for name in ("reserved-bytes", "gpu-index", "egl-index"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--reserved-uuid", action="append", default=[])
    parser.add_argument("--execute", action="store_true")
    a = parser.parse_args()
    if not a.execute:
        parser.error("An authorized single-GPU run requires --execute")
    manifest, rows, images = decode_capture(CAPTURE_DATA)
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
    capture_hash = canonical_json_hash(manifest)
    def write(row):
        print(json.dumps(row, ensure_ascii=True), flush=True)
    write({"record_type": "session", "scope": "standard Spatial states 0 and 1, S2 only",
           "model_revision": fast_rua.MODEL_REVISION, "model_sha256": fast_rua.MODEL_SHA256,
           "capture_sha256": capture_hash, "dtype": "bfloat16", "decoding": "greedy",
           "guided": False, "strong_prompt": True, "submission_tool": True, "gpu": gpu, "storage_preflight": storage,
           "load_seconds": load_seconds})
    for key in STANDARD_KEYS:
        row = rows[key]
        with contextlib.redirect_stdout(sys.stderr):
            out = fast_rua.run_case(case_for(row), True, images[key], processor, model, torch,
                                    guided=False, submit_tool=True)
        out.update(record_type="generation", task_id=key[0], state_id=key[1],
                   capture_sha256=capture_hash, image_sha256=row["image_sha256"],
                   initial_state_sha256=row["initial_state_sha256"],
                   semantic_screen={"status": "manual_review_required"})
        write(out)


if __name__ == "__main__":
    main()
