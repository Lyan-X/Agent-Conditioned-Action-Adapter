"""Generate unedited Fast-RUA language on captured, fingerprinted context scenes."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import time

from acaa_goal03.context_runtime import canonical_json_hash, validate_manifest
from acaa_goal03.fast_rua import MODEL_REVISION, MODEL_SHA256, run_case, sha256_file
from acaa_goal03.libero_cases import make_case
from acaa_goal03.openvla_bridge import check_storage, preflight_gpu


def image_paths(manifest, image_dir):
    result = {}
    for row in manifest["layouts"]:
        task, state = row["task_id"], row["state_id"]
        layout = "libero_spatial_t%d_s%d" % (task, state)
        path = Path(image_dir) / (layout + ".png")
        if sha256_file(path) != row["s2_image_sha256"]:
            raise ValueError("Captured image hash mismatch")
        result[layout] = path
    return result


def main():
    p = argparse.ArgumentParser()
    for name in ("manifest", "registry", "exclusions", "image-dir", "model", "output",
                 "project-root", "peer-project-root"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--feasibility-evidence")
    p.add_argument("--reserved-bytes", required=True, type=int)
    p.add_argument("--gpu-index", required=True, type=int)
    p.add_argument("--egl-index", required=True, type=int)
    p.add_argument("--reserved-uuid", action="append", default=[])
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if not a.execute:
        p.error("Execution requires --execute and an authorized allocation")
    root, output = Path(a.project_root).resolve(), Path(a.output).resolve()
    if root not in output.parents or output.exists():
        raise ValueError("Output must be a new file inside the authorized project")
    def read(path):
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    manifest, registry, exclusions = read(a.manifest), read(a.registry), read(a.exclusions)
    evidence = read(a.feasibility_evidence) if a.feasibility_evidence else None
    layouts = validate_manifest(manifest, registry, evidence, exclusions)
    images = image_paths(manifest, a.image_dir)
    storage = check_storage(root, a.peer_project_root, a.reserved_bytes, 16 * 1024**2)
    if sha256_file(Path(a.model) / "model.safetensors") != MODEL_SHA256:
        raise ValueError("Unexpected Fast-RUA checkpoint")
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "CUDA_CACHE_DISABLE": "1", "TOKENIZERS_PARALLELISM": "false"})
    sys.dont_write_bytecode = True
    gpu = preflight_gpu(a.gpu_index, a.egl_index, a.reserved_uuid)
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
    with output.open("x", encoding="utf-8") as out:
        def write(row):
            out.write(json.dumps(row, ensure_ascii=True) + "\n")
            out.flush()
        write({"record_type": "session", "model_revision": MODEL_REVISION,
               "model_sha256": MODEL_SHA256, "dtype": "bfloat16", "decoding": "greedy",
               "tool_scaffold": "prompt_guided", "submission_tool": True,
               "manifest_sha256": canonical_json_hash(manifest), "gpu": gpu,
               "storage_preflight": storage, "load_seconds": load_seconds})
        for row in layouts:
            task, state = row["task_id"], row["state_id"]
            layout = "libero_spatial_t%d_s%d" % (task, state)
            with Image.open(images[layout]) as source:
                image = source.convert("RGB")
            for family in ("C1", "C3", "C5"):
                for variant in (0, 1):
                    case = make_case(task, state, family, variant)
                    for strong in (False, True):
                        with contextlib.redirect_stdout(sys.stderr):
                            result = run_case(case, strong, image, processor, model, torch,
                                              guided=True, submit_tool=True)
                        result.update(record_type="generation", image_sha256=row["s2_image_sha256"])
                        write(result)


if __name__ == "__main__":
    main()
