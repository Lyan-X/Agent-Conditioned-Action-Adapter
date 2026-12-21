"""Generate a constraint-preserving language baseline with a preferred VLA grammar.

The template is optional and never supplies a target or destination. The wire
arm remains G+ for compatibility with the pinned replay; the exported study
labels this distinct prompt condition GC.
"""
import argparse
from contextlib import contextmanager, redirect_stdout
import json
import os
from pathlib import Path
import sys
import time

from acaa_goal03 import context_s2, development_context, fast_rua, nvidia_egl
from acaa_goal03 import openvla_bridge as bridge, openvla_bridge_guarded as guard
from acaa_goal03.context_runtime import canonical_json_hash
from acaa_goal03.libero_cases import make_case


def add_preferred_grammar(messages):
    result = [dict(m, content=[dict(c) for c in m["content"]]) for m in messages]
    result[0]["content"][0]["text"] += (
        " For simple pick-and-place instructions, prefer 'pick up <object description> "
        "and place it on <destination>' when it preserves the meaning. "
        "Include every relevant constraint, ordering requirement, and correction. "
        "Use additional sentences when the template cannot express them. "
        "Do not invent attributes or omit requirements.")
    return result


@contextmanager
def canonical_prompt():
    original = fast_rua.initial_messages
    def messages(case, image, strong, guided=False, submit_tool=False):
        if not (strong and guided and submit_tool):
            raise ValueError("Canonical condition requires the strong guided prompt")
        return add_preferred_grammar(original(case, image, strong, guided, submit_tool))
    fast_rua.initial_messages = messages
    try:
        yield
    finally:
        fast_rua.initial_messages = original


def main():
    p = argparse.ArgumentParser()
    for name in ("manifest", "registry", "exclusions", "image-dir", "model", "output",
                 "project-root", "peer-project-root"):
        p.add_argument("--" + name, required=True)
    for name in ("reserved-bytes", "gpu-index", "egl-index"):
        p.add_argument("--" + name, type=int, required=True)
    p.add_argument("--reserved-uuid", action="append", default=[])
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if not a.execute:
        p.error("An authorized allocation is required")
    project, output = Path(a.project_root).resolve(), Path(a.output).resolve()
    if project not in output.parents or output.exists():
        raise ValueError("A fresh project-owned output is required")
    def read(path):
        return json.loads(Path(path).read_text(encoding="utf8"))
    manifest, registry, exclusions = (read(x) for x in (a.manifest, a.registry, a.exclusions))
    layouts = development_context.validate_development_manifest(manifest, registry, exclusions=exclusions)
    images = context_s2.image_paths(manifest, a.image_dir)
    storage = guard.check_storage(project, a.peer_project_root, a.reserved_bytes, 16 * 1024**2)
    if fast_rua.sha256_file(Path(a.model) / "model.safetensors") != fast_rua.MODEL_SHA256:
        raise ValueError("Unexpected Fast-RUA checkpoint")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_CACHE_DISABLE="1",
                      PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false")
    sys.dont_write_bytecode = True
    with nvidia_egl.nvidia_mapping(bridge), canonical_prompt():
        gpu = bridge.preflight_gpu(a.gpu_index, a.egl_index, a.reserved_uuid)
        with redirect_stdout(sys.stderr):
            import torch
            from PIL import Image
            from transformers import AutoModelForImageTextToText, AutoProcessor
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("Exactly one checked GPU is required")
            start = time.perf_counter()
            processor = AutoProcessor.from_pretrained(a.model, local_files_only=True)
            model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16,
                local_files_only=True, attn_implementation="sdpa", device_map={"": 0}).eval()
            torch.cuda.synchronize()
            load_seconds = time.perf_counter() - start
        with output.open("x", encoding="utf8") as stream:
            def write(row):
                stream.write(json.dumps(row, ensure_ascii=True) + "\n")
                stream.flush()
            write({"record_type": "session", "model_revision": fast_rua.MODEL_REVISION,
                   "model_sha256": fast_rua.MODEL_SHA256, "dtype": "bfloat16", "decoding": "greedy",
                   "tool_scaffold": "prompt_guided_canonical", "submission_tool": True,
                   "manifest_sha256": canonical_json_hash(manifest), "gpu": gpu,
                   "storage_preflight": storage, "load_seconds": load_seconds})
            for row in layouts:
                layout = "libero_spatial_t%d_s%d" % (row["task_id"], row["state_id"])
                with Image.open(images[layout]) as source:
                    image = source.convert("RGB")
                for family in ("C1", "C3", "C5"):
                    for variant in (0, 1):
                        case = make_case(row["task_id"], row["state_id"], family, variant)
                        with redirect_stdout(sys.stderr):
                            result = fast_rua.run_case(case, True, image, processor, model, torch,
                                                       guided=True, submit_tool=True)
                        result.update(record_type="generation", image_sha256=row["s2_image_sha256"])
                        write(result)


if __name__ == "__main__":
    main()
