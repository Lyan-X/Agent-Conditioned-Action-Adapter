"""Post-capture language-only diagnostic. Invalid physical pairs remain labeled."""
import base64
import contextlib
import csv
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .benchmark import baseline_text, structured_trace
from .fast_rua import MODEL_REVISION, MODEL_SHA256, run_case, sha256_file
from .libero_cases import make_case
from .openvla_bridge import canonical_pci, check_storage, egl_pci_devices, preflight_gpu

PROTOCOL_DATA = None
PROTOCOL_SHA256 = None
MANIFEST_DATA = None
MANIFEST_SHA256 = None
IMAGE_DATA = None
RUNTIME_DATA = None


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tool_screen(row, case):
    _, _, expected = structured_trace(case)
    calls = row.get("tools", [])
    if row["status"] != "completed" or not calls:
        return False
    last = calls[-1]
    if last.get("name") != "submit_instruction" or not last.get("result", {}).get("accepted"):
        return False
    actual = calls[:-1]
    if len(actual) != len(expected) or any(c.get("error") for c in actual):
        return False
    return all(a.get("name") == e["name"] and a.get("arguments") == e["arguments"]
               and a.get("result") == e["result"] for a, e in zip(actual, expected))


def egl_index(index):
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,pci.bus_id",
                                     "--format=csv,noheader,nounits"], text=True)
    rows = csv.reader(output.splitlines())
    pci = next(canonical_pci(row[1]) for row in rows if int(row[0]) == index)
    matches = [i for i, value in egl_pci_devices().items() if value == pci]
    if len(matches) != 1:
        raise RuntimeError("Cannot map GPU to a unique physical EGL device")
    return matches[0]


def run(runtime):
    plan, manifest = PROTOCOL_DATA, MANIFEST_DATA
    if not plan or not manifest or not IMAGE_DATA or not runtime.get("execute"):
        raise ValueError("Verified bundle and explicit execution required")
    if manifest["protocol_sha256"] != PROTOCOL_SHA256 or manifest["official_initial_states_opened"]:
        raise ValueError("Unexpected capture scope")
    records = manifest["records"]
    if [r["task"] for r in records] != plan["tasks"] or [r["physical_pair_valid"] for r in records] != plan["original_pair_valid"]:
        raise ValueError("Registered validity labels changed")
    images = {}
    for row in records:
        task = row["task"]
        item = IMAGE_DATA[str(task)]
        raw = base64.b64decode(item["png"], validate=True)
        if sha(raw) != row["image_sha256"] or sha(raw) != item["sha256"]:
            raise ValueError("Image hash mismatch")
        images[task] = raw
    root = Path(runtime["project_root"]).resolve()
    parent = Path(runtime["peer_parent"]).resolve()
    peers = [p.resolve() for p in parent.iterdir() if p.is_dir() and not p.is_symlink()
             and "residual" in p.name.lower()]
    if len(peers) != 1:
        raise ValueError("Ambiguous peer project")
    storage = check_storage(root, peers[0], runtime["reserved_bytes"], 0)
    if sha256_file(Path(runtime["model"]) / "model.safetensors") != MODEL_SHA256:
        raise ValueError("Unexpected Fast-RUA checkpoint")
    index = runtime["gpu_index"]
    egl = egl_index(index)
    gpu = preflight_gpu(index, egl, runtime["reserved_uuid"])
    gpu["uuid_sha256"] = sha(gpu.pop("uuid").encode())
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_CACHE_DISABLE="1",
                      PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false",
                      HF_HUB_DISABLE_TELEMETRY="1", OPENBLAS_NUM_THREADS="1")
    sys.dont_write_bytecode = True
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        from PIL import Image
        from transformers import AutoModelForImageTextToText, AutoProcessor
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one checked GPU must be visible")
        torch.manual_seed(plan["model_seed"])
        start = time.perf_counter()
        processor = AutoProcessor.from_pretrained(runtime["model"], local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(runtime["model"], dtype=torch.bfloat16,
            local_files_only=True, attn_implementation="sdpa", device_map={"": 0}).eval()
        torch.cuda.synchronize()
        load_seconds = time.perf_counter() - start
    def write(row):
        print(json.dumps(row, ensure_ascii=True), flush=True)
    write({"record_type": "session", "scope": "post_capture_language_only", "input_manifest": manifest,
           "protocol_sha256": PROTOCOL_SHA256, "input_manifest_sha256": MANIFEST_SHA256,
           "model_revision": MODEL_REVISION, "model_sha256": MODEL_SHA256,
           "dtype": "bfloat16", "decoding": "greedy", "gpu": gpu, "storage_preflight": storage,
           "load_seconds": load_seconds, "guided": True, "submission_tool": True})
    for item in records:
        task, seed, layout = item["task"], item["seed"], item["layout"]
        with Image.open(io.BytesIO(images[task])) as im:
            image = im.convert("RGB")
        if item["full_pixels"] is not None and sha(image.tobytes()) != item["full_pixels"]:
            raise ValueError("Decoded image hash mismatch")
        for family in plan["families"]:
            for variant in (0, 1):
                case = replace(make_case(task, seed, family, variant), layout=layout)
                target, dest, trace = structured_trace(case)
                if (target, dest) != (case.expected_target, case.expected_destination):
                    raise ValueError("Structured control differs from reference")
                write({"record_type": "control", "case": case.key, "family": family,
                       "layout": layout, "variant": variant, "image_sha256": sha(images[task]),
                       "physical_pair_valid": item["physical_pair_valid"],
                       "texts": {arm: baseline_text(case, arm) for arm in ("U", "F", "T", "C")},
                       "legal_lookups": trace})
                for strong in (False, True):
                    with contextlib.redirect_stdout(sys.stderr):
                        row = run_case(case, strong, image, processor, model, torch,
                                       guided=True, submit_tool=True)
                    row.update(record_type="generation", image_sha256=sha(images[task]),
                               reference_target=target, reference_destination=dest,
                               physical_pair_valid=item["physical_pair_valid"])
                    row["clean_canonical_tool_trace"] = tool_screen(row, case)
                    write(row)
