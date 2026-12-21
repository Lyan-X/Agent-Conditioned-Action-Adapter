"""Resident Fast-RUA worker for a resource-limited end-to-end timing pilot."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sys

GIB = 1024 ** 3


def memory_limits(free_gpu, available_cpu):
    if free_gpu < 5 * GIB or available_cpu < 24 * GIB:
        raise RuntimeError("Insufficient capacity for the offloaded timing pilot")
    return {0: min(3 * GIB, free_gpu - 2 * GIB), "cpu": 16 * GIB}


def available_memory():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("Cannot verify available host memory")


def main():
    wire = sys.stdout
    def send(value):
        wire.write(json.dumps(value, ensure_ascii=True, allow_nan=False) + "\n")
        wire.flush()
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        from PIL import Image
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from acaa_goal03 import fast_rua
        from acaa_goal03.libero_cases import make_case
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one preflighted GPU is required")
        torch.set_num_threads(4)
        free, _ = torch.cuda.mem_get_info()
        limits = memory_limits(free, available_memory())
        model_dir = Path(os.environ["ACAA_S2_MODEL"])
        if fast_rua.sha256_file(model_dir / "model.safetensors") != fast_rua.MODEL_SHA256:
            raise ValueError("Fast-RUA checkpoint mismatch")
        processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16,
            local_files_only=True, attn_implementation="sdpa", device_map="auto",
            max_memory=limits, offload_state_dict=False).eval()
        placement = list(model.hf_device_map.values())
        if "disk" in placement or "cpu" not in placement or 0 not in placement:
            raise RuntimeError("Expected bounded GPU and CPU placement without disk offload")
    send({"event": "ready", "placement": "GPU and CPU offload", "gpu_limit_bytes": limits[0],
          "cpu_limit_bytes": limits["cpu"], "dtype": "bfloat16"})
    image_dir = Path(os.environ["ACAA_CAPTURE_DIR"]).resolve(strict=True)
    for line in sys.stdin:
        req = json.loads(line)
        task, state, family, variant = req["task"], req["state"], req["family"], req["variant"]
        name = "libero_spatial_t%d_s%d.png" % (task, state)
        path = (image_dir / name).resolve(strict=True)
        if path.parent != image_dir or hashlib.sha256(path.read_bytes()).hexdigest() != req["image_sha256"]:
            raise ValueError("Captured image mismatch")
        with Image.open(path) as source:
            image = source.convert("RGB")
        case = make_case(task, state, family, variant)
        with contextlib.redirect_stdout(sys.stderr):
            result = fast_rua.run_case(case, req["strong"], image, processor, model, torch,
                                       guided=True, submit_tool=True)
        send({"event": "generation", "result": result})


if __name__ == "__main__":
    main()
