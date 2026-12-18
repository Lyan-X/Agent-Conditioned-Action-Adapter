"""Audit the real OpenVLA-OFT processor on CPU without loading model weights."""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

from acaa_goal03.benchmark import baseline_text, make_case as make_symbolic_case
from acaa_goal03.inventory import inventory
from acaa_goal03.oft_assets import FILES, REPOSITORY, REVISION, verify
from acaa_goal03.openvla_bridge import LIBERO_COMMIT, OFT_COMMIT, TokenAuditProcessor, git_head


def official_template(upstream):
    """Check the pinned source's prompt expression against the local rendering."""
    source = (upstream / "experiments/robot/openvla_utils.py").read_text(encoding="utf-8")
    module = ast.parse(source)
    function = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "get_vla_action")
    assignments = [n for n in ast.walk(function) if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "prompt" for t in n.targets)]
    expected = ast.parse('f"In: What action should the robot take to {task_label.lower()}?\\nOut:"',
                         mode="eval").body
    if len(assignments) != 1 or ast.dump(assignments[0].value) != ast.dump(expected):
        raise ValueError("Official prompt template changed")


def prompt(text):
    return f"In: What action should the robot take to {text.lower()}?\nOut:"


def checked_assets(folder, lock):
    if lock["repository"] != REPOSITORY or lock["revision"] != REVISION:
        raise ValueError("Unexpected model identity")
    records = {r["name"]: r for r in lock["files"]}
    for name in FILES:
        verify((folder / name).read_bytes(), records[name])
    return {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in FILES}


def camera_inputs(directory):
    manifest = json.loads((directory / "capture.json").read_text(encoding="utf-8"))
    images = {}
    for row in manifest["records"]:
        if row["file"] != row["skill"] + ".png":
            raise ValueError("Unexpected capture path")
        path = directory / row["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["image_sha256"]:
            raise ValueError("Capture hash mismatch")
        images[row["skill"]] = (path, row["image_sha256"])
    if set(images) != {"pick", "drawer", "push"}:
        raise ValueError("Missing capture")
    return images


def main():
    p = argparse.ArgumentParser()
    for name in ("assets", "lock", "upstream", "libero", "images", "s2-records",
                 "cache-dir", "output", "summary"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    assets, upstream, libero = (Path(x).resolve() for x in (a.assets, a.upstream, a.libero))
    cache, output, summary = (Path(x).resolve() for x in (a.cache_dir, a.output, a.summary))
    if cache.exists() or output.exists() or summary.exists() or output == summary:
        raise FileExistsError("Use new cache and output paths")
    if git_head(upstream) != OFT_COMMIT or git_head(libero) != LIBERO_COMMIT:
        raise ValueError("Unpinned upstream source")
    official_template(upstream)
    lock = json.loads(Path(a.lock).read_text(encoding="utf-8"))
    asset_hashes = checked_assets(assets, lock)
    image_records = camera_inputs(Path(a.images))
    source_raw = Path(a.s2_records).read_bytes()
    s2 = [json.loads(line) for line in source_raw.decode("utf-8-sig").splitlines() if line.strip()]
    cache.mkdir(parents=True)
    os.environ.update(HF_HOME=str(cache / "hf"), HF_MODULES_CACHE=str(cache / "modules"),
                      TORCH_HOME=str(cache / "torch"), HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
    import sys
    sys.dont_write_bytecode = True
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    torch.set_num_threads(1)
    start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(str(assets), trust_remote_code=True, local_files_only=True)
    wrapped = TokenAuditProcessor(processor)
    images = {}
    for key, (path, _) in image_records.items():
        with Image.open(path) as im:
            images[key] = im.convert("RGB")
    keys = sorted(images)
    counts = defaultdict(Counter)
    lengths = defaultdict(list)
    observations = []
    parity = 0
    pixel_by_image = {}

    def pixel_hash(tensor):
        # Record the actual bfloat16 values passed to the model.
        return hashlib.sha256(tensor.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()

    def process(text, image_key, use_wrapper):
        full = prompt(text)
        result = (wrapped if use_wrapper else processor)(full, images[image_key]).to("cpu", dtype=torch.bfloat16)
        if result["pixel_values"].shape != (1, 6, 224, 224):
            raise ValueError("Unexpected fused image shape")
        if not torch.isfinite(result["pixel_values"]).all():
            raise ValueError("Nonfinite image tensor")
        audit = wrapped.take() if use_wrapper else []
        if use_wrapper and (len(audit) != 1 or not audit[0]["matches_untruncated_text"]):
            raise ValueError("Processor token audit mismatch")
        ph = pixel_hash(result["pixel_values"])
        if image_key in pixel_by_image and pixel_by_image[image_key] != ph:
            raise ValueError("Image processing changed with text")
        pixel_by_image[image_key] = ph
        return full, result, audit

    with output.open("x", encoding="utf-8", newline="\n") as out:
        def write(row):
            out.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            out.flush()

        def record(group, key, text, image_key, pair=False, upstream_status=None):
            nonlocal parity
            counts[group]["attempted"] += 1
            if not text:
                counts[group]["no_text"] += 1
                write({"type": "skipped", "group": group, "key": key, "upstream_status": upstream_status})
                return
            full, result, audit = process(text, image_key, True)
            ids = result["input_ids"][0].tolist()
            mask = result["attention_mask"][0].tolist()
            if len(ids) != len(mask) or not all(mask):
                raise ValueError("Unexpected attention mask")
            if pair:
                full0, raw, _ = process(text, image_key, False)
                if full0 != full or any(not torch.equal(raw[k], result[k]) for k in
                                         ("input_ids", "attention_mask", "pixel_values")):
                    raise ValueError("Wrapped processor differs from upstream")
                parity += 1
            counts[group]["processed"] += 1
            counts[group]["over_model_max"] += len(ids) > processor.tokenizer.model_max_length
            lengths[group].append(len(ids))
            row = {"type": "processor", "group": group, "key": key, "task_text": text,
                   "prompt": full, "input_ids": ids, "attention_mask": mask,
                   "image_fixture": image_key, "image_sha256": image_records[image_key][1],
                   "pixel_shape": list(result["pixel_values"].shape),
                   "pixel_dtype": str(result["pixel_values"].dtype),
                   "pixel_bfloat16_sha256": pixel_by_image[image_key],
                   "token_audit": audit, "wrapped_equals_raw": True if pair else None}
            write(row)

        for task in inventory(libero):
            key = [task["suite"], task["task_id"]]
            record("official_prompt_B0_B1", key, task["official_prompt"], keys[task["task_id"] % 3], True)
        for layout in range(4):
            for family in ("C1", "C3", "C5"):
                for variant in (0, 1):
                    case = make_symbolic_case(family, layout, variant)
                    for arm in ("U", "F", "T", "C"):
                        record("symbolic_" + arm, [case.key, arm], baseline_text(case, arm), keys[layout % 3])
        for row in s2[1:]:
            if row.get("record_type") != "generation":
                raise ValueError("Unexpected S2 record")
            layout = int(row["layout"].rsplit("_", 1)[1])
            record("historical_" + row["arm"], [row["case"], row["arm"]],
                   row["final_text"] if row["status"] == "completed" else "",
                   keys[layout % 3], upstream_status=row["status"])
    versions = {name: importlib.metadata.version(name) for name in
                ("torch", "torchvision", "transformers", "tokenizers", "timm", "numpy",
                 "pillow", "sentencepiece", "huggingface-hub")}
    result = {"scope": "Real official CPU processor only. Image fixtures are unrelated to task prompts. No VLA model or simulator rollout.",
              "model_revision": REVISION, "upstream_commit": OFT_COMMIT, "libero_commit": LIBERO_COMMIT,
              "asset_sha256": asset_hashes, "s2_source_sha256": hashlib.sha256(source_raw).hexdigest(),
              "image_sha256": {k: v[1] for k, v in image_records.items()},
              "processor": type(processor).__name__, "tokenizer": type(processor.tokenizer).__name__,
              "tokenizer_max_length": processor.tokenizer.model_max_length,
              "versions": versions, "counts": {k: dict(v) for k, v in counts.items()},
              "token_lengths": {k: {"min": min(v), "max": max(v)} for k, v in lengths.items()},
              "wrapped_raw_equal_pairs": parity, "seconds": time.perf_counter() - start,
              "limits": ["No official image states", "No upstream TensorFlow crop or resize",
                         "No real wrist view", "No model forward, actions or closed-loop evaluation"]}
    with summary.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
