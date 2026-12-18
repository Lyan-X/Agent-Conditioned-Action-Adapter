"""Real Fast-RUA generation on audited paired development frames."""
import argparse
import base64
import contextlib
import hashlib
import io
import json
import os
import sys
import time

from acaa_goal03.fast_rua import MODEL_REVISION, MODEL_SHA256, run_case, sha256_file
from acaa_goal03.openvla_bridge import check_storage, preflight_gpu
from acaa_goal03.paired_context_common import SEEDS, SKILLS, context_fixture, sha
from acaa_goal03.skill_contexts import FAMILIES

# The in-memory bundle supplies only audited frame bytes and the protocol hash.
CAPTURE_DATA = None
PROTOCOL_SHA256 = None


def verified_frames(data):
    expected = {(skill, seed) for skill in SKILLS for seed in SEEDS}
    if not isinstance(data, dict) or set(data) != expected:
        raise ValueError("Incomplete frame bundle")
    result = {}
    for key, item in data.items():
        raw = base64.b64decode(item["png"], validate=True)
        if sha(raw) != item["image_sha256"]:
            raise ValueError("Frame hash mismatch")
        result[key] = raw
    return result


def main():
    p = argparse.ArgumentParser()
    for name in ("model", "project-root", "peer-project-root"):
        p.add_argument("--" + name, required=True)
    for name in ("reserved-bytes", "gpu-index", "egl-index"):
        p.add_argument("--" + name, required=True, type=int)
    p.add_argument("--reserved-uuid", action="append", default=[])
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if not a.execute:
        p.error("Use --execute for the authorized single-GPU run")
    frames = verified_frames(CAPTURE_DATA)
    storage = check_storage(a.project_root, a.peer_project_root, a.reserved_bytes, 0)
    from pathlib import Path
    if sha256_file(Path(a.model) / "model.safetensors") != MODEL_SHA256:
        raise ValueError("Unexpected model checkpoint")
    gpu = preflight_gpu(a.gpu_index, a.egl_index, a.reserved_uuid)
    gpu["uuid_sha256"] = hashlib.sha256(gpu.pop("uuid").encode()).hexdigest()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_CACHE_DISABLE="1",
                      TOKENIZERS_PARALLELISM="false", OPENBLAS_NUM_THREADS="1")
    sys.dont_write_bytecode = True
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        from PIL import Image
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
    write({"record_type": "session", "scope": "development paired visual S2 only",
           "model_revision": MODEL_REVISION, "model_sha256": MODEL_SHA256,
           "protocol_sha256": PROTOCOL_SHA256, "dtype": "bfloat16", "decoding": "greedy",
           "gpu": gpu, "storage_preflight": storage, "load_seconds": load_seconds,
           "guided": True, "submission_tool": True})
    for skill in SKILLS:
        for seed in SEEDS:
            raw = frames[skill, seed]
            with Image.open(io.BytesIO(raw)) as im:
                image = im.convert("RGB")
            for family in FAMILIES:
                for variant in (0, 1):
                    case, reference, lookups = context_fixture(skill, family, variant, seed)
                    for strong in (False, True):
                        with contextlib.redirect_stdout(sys.stderr):
                            row = run_case(case, strong, image, processor, model, torch,
                                           guided=True, submit_tool=True)
                        row.update(skill=skill, seed=seed, reference=reference,
                                   image_sha256=sha(raw), legal_lookups=lookups)
                        write(row)


if __name__ == "__main__":
    main()
