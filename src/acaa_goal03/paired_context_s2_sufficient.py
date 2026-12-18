"""Matched S2 text controls with a complete user instruction."""
import argparse
import base64
import contextlib
from dataclasses import replace
import hashlib
import io
import os
from pathlib import Path
import sys
import time

from acaa_goal03.fast_rua import MODEL_REVISION, MODEL_SHA256, run_case, sha256_file
from acaa_goal03.openvla_bridge import check_storage, preflight_gpu
from acaa_goal03.paired_context_common import FAMILIES, SEEDS, SKILLS, context_fixture, sha
from acaa_goal03.paired_context_s2 import verified_frames

CAPTURE_DATA = None
PROTOCOL_SHA256 = None
SUBSET = SEEDS[:2]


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
    import json
    def write(row):
        print(json.dumps(row, ensure_ascii=True), flush=True)
    write({"record_type": "session", "scope": "complete-instruction matched development control",
           "protocol_sha256": PROTOCOL_SHA256, "model_revision": MODEL_REVISION,
           "model_sha256": MODEL_SHA256, "gpu": gpu, "storage_preflight": storage,
           "load_seconds": load_seconds, "dtype": "bfloat16", "decoding": "greedy",
           "seeds": SUBSET, "guided": True, "submission_tool": True})
    for skill in SKILLS:
        for seed in SUBSET:
            raw = frames[skill, seed]
            with Image.open(io.BytesIO(raw)) as source:
                image = source.convert("RGB")
            for family in FAMILIES:
                for variant in (0, 1):
                    case, reference, lookups = context_fixture(skill, family, variant, seed)
                    # The complete instruction is the explicitly supplied user input.
                    sufficient = replace(case, instruction=reference)
                    for strong in (False, True):
                        with contextlib.redirect_stdout(sys.stderr):
                            row = run_case(sufficient, strong, image, processor, model, torch,
                                           guided=True, submit_tool=True)
                        row.update(skill=skill, seed=seed, reference=reference,
                                   image_sha256=sha(raw), legal_lookups=lookups,
                                   user_instruction=reference, context_condition="sufficient")
                        write(row)


if __name__ == "__main__":
    main()
