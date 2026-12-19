"""Factorial target and destination tool reasoning on fixed development frames."""
import argparse
import base64
import contextlib
import csv
import hashlib
import io
import json
import os
import random
import subprocess
import sys
import time

from acaa_goal03.benchmark import Case, structured_trace
from acaa_goal03.fast_rua import MODEL_REVISION, MODEL_SHA256, run_case, sha256_file
from acaa_goal03.openvla_bridge import canonical_pci, check_storage, egl_pci_devices, preflight_gpu

CAPTURE_DATA = None
PROTOCOL_DATA = None
PROTOCOL_SHA256 = None
TARGETS = ("the black bowl on the cookie box", "the black bowl on the cabinet")
DESTINATIONS = ("the plate", "the marked table region")


def make_factorial_case(seed, target_index, destination_index):
    if target_index not in (0, 1) or destination_index not in (0, 1):
        raise ValueError("Invalid factorial cell")
    ids = list(map(str, random.Random(seed).sample(range(100, 999), 4)))
    target, destination = TARGETS[target_index], DESTINATIONS[destination_index]
    return Case("C3", "factorial_" + str(seed), 2 * target_index + destination_index,
                "Carry out the current order.", (),
                {"current": {"product_id": ids[target_index],
                             "destination_id": ids[2 + destination_index]}},
                {ids[i]: {"target": TARGETS[i]} for i in range(2)},
                {ids[2+i]: {"destination": DESTINATIONS[i]} for i in range(2)},
                target, destination)


def clean_trace(row, case):
    if row.get("status") != "completed":
        return False
    tools = row.get("tools", [])
    if any(t.get("error") for t in tools) or len(tools) != 4:
        return False
    if tools[0].get("name") != "lookup_order" or tools[-1].get("name") != "submit_instruction":
        return False
    if not tools[-1].get("result", {}).get("accepted"):
        return False
    _, _, expected = structured_trace(case)
    actual = tools[:3]
    expected_by_name = {t["name"]: t for t in expected}
    if len({t.get("name") for t in actual}) != 3:
        return False
    return all(t.get("name") in expected_by_name and
               t.get("arguments") == expected_by_name[t["name"]]["arguments"] and
               t.get("result") == expected_by_name[t["name"]]["result"] for t in actual)


def egl_index_for_gpu(index):
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,pci.bus_id",
                                      "--format=csv,noheader,nounits"], text=True)
    rows = list(csv.reader(output.splitlines()))
    pci = next(canonical_pci(r[1]) for r in rows if int(r[0]) == index)
    matches = [i for i, value in egl_pci_devices().items() if value == pci]
    if len(matches) != 1:
        raise RuntimeError("Cannot map the selected GPU to one EGL device")
    return matches[0]


def main():
    parser = argparse.ArgumentParser()
    for name in ("model", "project-root", "peer-project-root"):
        parser.add_argument("--" + name, required=True)
    for name in ("reserved-bytes", "gpu-index"):
        parser.add_argument("--" + name, required=True, type=int)
    parser.add_argument("--reserved-uuid", action="append", default=[])
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute or not PROTOCOL_DATA or not CAPTURE_DATA:
        parser.error("A verified bundle and --execute are required")
    frames = {}
    for seed in PROTOCOL_DATA["seeds"]:
        item = CAPTURE_DATA[str(seed)]
        raw = base64.b64decode(item["png"], validate=True)
        if hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError("Frame hash mismatch")
        frames[seed] = raw
    storage = check_storage(args.project_root, args.peer_project_root, args.reserved_bytes, 0)
    from pathlib import Path
    if sha256_file(Path(args.model) / "model.safetensors") != MODEL_SHA256:
        raise ValueError("Unexpected Fast-RUA checkpoint")
    egl = egl_index_for_gpu(args.gpu_index)
    gpu = preflight_gpu(args.gpu_index, egl, args.reserved_uuid)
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
        processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16,
            local_files_only=True, attn_implementation="sdpa", device_map={"": 0}).eval()
        torch.cuda.synchronize()
        load_seconds = time.perf_counter() - start

    def write(row):
        print(json.dumps(row, ensure_ascii=True), flush=True)

    write({"record_type": "session", "scope": "fixed development frames, language only",
           "protocol_sha256": PROTOCOL_SHA256, "model_revision": MODEL_REVISION,
           "model_sha256": MODEL_SHA256, "dtype": "bfloat16", "decoding": "greedy",
           "gpu": gpu, "storage_preflight": storage, "load_seconds": load_seconds,
           "guided": True, "submission_tool": True})
    for seed, raw in frames.items():
        with Image.open(io.BytesIO(raw)) as im:
            image = im.convert("RGB")
        for target_index in (0, 1):
            for destination_index in (0, 1):
                case = make_factorial_case(seed, target_index, destination_index)
                target, destination, lookups = structured_trace(case)
                if (target, destination) != (case.expected_target, case.expected_destination):
                    raise ValueError("Structured control mismatch")
                for strong in (False, True):
                    with contextlib.redirect_stdout(sys.stderr):
                        row = run_case(case, strong, image, processor, model, torch,
                                       guided=True, submit_tool=True)
                    row.update(seed=seed, target_index=target_index, destination_index=destination_index,
                               reference_target=target, reference_destination=destination,
                               legal_lookups=lookups, clean_trace=clean_trace(row, case),
                               image_sha256=CAPTURE_DATA[str(seed)]["sha256"])
                    write(row)


if __name__ == "__main__":
    main()
