"""Audit official OpenVLA text processing on paired development inputs, on CPU."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from acaa_goal03.oft_assets import REVISION
from acaa_goal03.oft_preprocess import checked_assets, official_template, prompt
from acaa_goal03.openvla_bridge import LIBERO_COMMIT, OFT_COMMIT, TokenAuditProcessor, git_head
from acaa_goal03.paired_context_common import FAMILIES, SEEDS, SKILLS, context_fixture, sha

ROOT = Path(__file__).resolve().parents[2]
BASE = "research/goal03_language/"
CAPTURE = BASE + "figures/paired_context_capture_001"
RUN = BASE + "runs/g03_20261219_paired_context_s2_001.jsonl"
CONTROLS = BASE + "PAIRED_LANGUAGE_CONTROLS.json"
PRIOR = BASE + "PAIRED_CONTEXT_RESULTS.json"
LOCK = BASE + "openvla_model_lock.json"
CODE = ("src/acaa_goal03/paired_processor_audit.py", "src/acaa_goal03/oft_preprocess.py",
        "src/acaa_goal03/openvla_bridge.py", "src/acaa_goal03/paired_context_common.py")


def protocol(root=ROOT):
    data = (RUN, CONTROLS, PRIOR, LOCK, CAPTURE + "/capture.jsonl")
    return {
        "schema": 1, "model_revision": REVISION, "oft_commit": OFT_COMMIT,
        "libero_commit": LIBERO_COMMIT, "scope": "CPU primary-view processor only",
        "expected_cases": 72, "expected_inputs": 432,
        "groups": ["U", "F", "T", "C", "G", "G+"],
        "data_sha256": {n: sha((root / n).read_bytes()) for n in data},
        "code_sha256_lf": {n: sha((root / n).read_text(encoding="utf-8-sig").encode()) for n in CODE},
        "limits": ["No wrist view, proprioception or model forward", "No robot success measurement"],
    }


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def build_inputs(root=ROOT):
    prior = read_json(root / PRIOR)
    capture = root / CAPTURE
    if sha((capture / "capture.jsonl").read_bytes()) != prior["capture_sha256"]:
        raise ValueError("Capture identity changed")
    if sha((root / RUN).read_bytes()) != prior["s2_sha256"]:
        raise ValueError("S2 identity changed")
    caprows = read_rows(capture / "capture.jsonl")
    pairs = {(r["skill"], r["seed"]): r for r in caprows[1:]}
    expected_pairs = {(s, n) for s in SKILLS for n in SEEDS}
    if len(pairs) != len(caprows) - 1 or set(pairs) != expected_pairs:
        raise ValueError("Invalid capture membership")
    controls = read_json(root / CONTROLS)["records"]
    controls = {(r["skill"], r["seed"], r["family"], r["variant"]): r for r in controls}
    expected = {(s, n, f, v) for s in SKILLS for n in SEEDS for f in FAMILIES for v in (0, 1)}
    if len(controls) != 72 or set(controls) != expected:
        raise ValueError("Invalid control membership")
    generations = read_rows(root / RUN)
    generated = {(r["skill"], r["seed"], r["family"], r["variant"], r["arm"]): r for r in generations[1:]}
    if len(generated) != len(generations) - 1 or set(generated) != {(*k, a) for k in expected for a in ("G", "G+")}:
        raise ValueError("Invalid generation membership")
    inputs = []
    for k in sorted(expected):
        skill, seed, family, variant = k
        pair = pairs[skill, seed]
        if not pair["pair_valid"]:
            raise ValueError("Invalid physical pair")
        variants = pair["variants"]
        image = variants[variant]
        name = skill + "_" + str(seed) + "_v" + str(variant) + ".png"
        if (image["status"] != "captured" or image["image_file"] != name
                or image["rgb_sha256"] != variants[0]["rgb_sha256"]
                or sha((capture / name).read_bytes()) != image["image_sha256"]):
            raise ValueError("Image identity mismatch")
        _, reference, tools = context_fixture(skill, family, variant, seed)
        control = controls[k]
        if control["F"] != reference or control["T"] != reference:
            raise ValueError("Reference or deterministic text mismatch")
        if control["tool_trace"] != tools:
            raise ValueError("Tool trace mismatch")
        for arm in ("U", "F", "T", "C", "G", "G+"):
            if arm in ("G", "G+"):
                row = generated[(*k, arm)]
                if (row["reference"] != reference or row["legal_lookups"] != tools
                        or row["image_sha256"] != variants[0]["image_sha256"]):
                    raise ValueError("Generation context mismatch")
                text = row["final_text"] if row["status"] == "completed" else ""
            else:
                text = control[arm]
            inputs.append({"skill": skill, "seed": seed, "family": family, "variant": variant,
                           "arm": arm, "text": text, "image": capture / name,
                           "image_sha256": image["image_sha256"]})
    return inputs


def execute(args):
    expected = read_json(Path(args.protocol))
    if expected != protocol():
        raise ValueError("Protocol or source identity changed")
    assets, upstream, libero = map(lambda x: Path(x).resolve(), (args.assets, args.upstream, args.libero))
    cache, output, summary = map(lambda x: Path(x).resolve(), (args.cache_dir, args.output, args.summary))
    if os.name == "nt" and any(p.drive.upper() != "D:" for p in (cache, output, summary)):
        raise ValueError("Windows outputs must be on D:")
    if len({cache, output, summary}) != 3 or any(p.exists() for p in (cache, output, summary)):
        raise FileExistsError("Fresh output and cache paths required")
    if git_head(upstream) != OFT_COMMIT or git_head(libero) != LIBERO_COMMIT:
        raise ValueError("Unpinned upstream")
    assets_hash = checked_assets(assets, read_json(ROOT / LOCK))
    official_template(upstream)
    inputs = build_inputs()
    cache.mkdir(parents=True)
    os.environ.update(HF_HOME=str(cache / "hf"), HF_MODULES_CACHE=str(cache / "modules"),
                      TORCH_HOME=str(cache / "torch"), XDG_CACHE_HOME=str(cache / "xdg"),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="",
                      PYTHONDONTWRITEBYTECODE="1")
    sys.dont_write_bytecode = True
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    torch.set_num_threads(1)
    start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(str(assets), trust_remote_code=True, local_files_only=True)
    wrapped = TokenAuditProcessor(processor)
    images, pixels, counts, lengths, token_hashes = {}, {}, defaultdict(Counter), defaultdict(list), {}

    def pixel_hash(tensor):
        return sha(tensor.contiguous().view(torch.int16).numpy().tobytes())

    with output.open("x", encoding="utf-8", newline="\n") as out:
        for item in inputs:
            arm, text = item["arm"], item["text"]
            key = tuple(item[k] for k in ("skill", "seed", "family", "variant"))
            row = dict(zip(("skill", "seed", "family", "variant"), key))
            row.update(arm=arm, image_sha256=item["image_sha256"], text_sha256=sha(text.encode()))
            counts[arm]["planned"] += 1
            if not text:
                row["status"] = "no_text"
                counts[arm]["no_text"] += 1
            else:
                path = item["image"]
                if path not in images:
                    with Image.open(path) as im:
                        images[path] = im.convert("RGB")
                full = prompt(text)
                value = wrapped(full, images[path]).to("cpu", dtype=torch.bfloat16)
                audit = wrapped.take()
                raw = processor(full, images[path]).to("cpu", dtype=torch.bfloat16)
                if len(audit) != 1 or any(not torch.equal(value[k], raw[k]) for k in
                                         ("input_ids", "attention_mask", "pixel_values")):
                    raise ValueError("Raw and wrapped processor differ")
                if value["pixel_values"].shape != (1, 6, 224, 224) or not torch.isfinite(value["pixel_values"]).all():
                    raise ValueError("Invalid primary image tensor")
                ids = value["input_ids"][0].tolist()
                mask = value["attention_mask"][0].tolist()
                if len(ids) != len(mask) or not all(mask):
                    raise ValueError("Invalid attention mask")
                ph = pixel_hash(value["pixel_values"])
                if pixels.setdefault(path, ph) != ph:
                    raise ValueError("Text changed the image tensor")
                ids_hash = sha(json.dumps(ids, separators=(",", ":")).encode())
                token_hashes[key, arm] = ids_hash
                counts[arm]["processed"] += 1
                counts[arm]["truncated"] += not audit[0]["matches_untruncated_text"]
                counts[arm]["over_model_max"] += len(ids) > processor.tokenizer.model_max_length
                lengths[arm].append(len(ids))
                row.update(status="processed", prompt_sha256=sha(full.encode()), tokens=len(ids),
                           token_ids_sha256=ids_hash, token_audit=audit[0], pixel_bfloat16_sha256=ph,
                           raw_wrapper_equal=True, pixel_shape=list(value["pixel_values"].shape))
            out.write(json.dumps(row, sort_keys=True) + "\n")
            out.flush()
    ft = sum(token_hashes.get((k, "F")) == token_hashes.get((k, "T"))
             for k in {tuple(i[n] for n in ("skill", "seed", "family", "variant")) for i in inputs})
    result = {"scope": expected["scope"], "protocol_sha256": sha(Path(args.protocol).read_bytes()),
              "model_revision": REVISION, "asset_sha256": assets_hash,
              "processor": type(processor).__name__, "tokenizer": type(processor.tokenizer).__name__,
              "model_max_length": processor.tokenizer.model_max_length, "counts": dict(counts),
              "token_lengths": {a: {"min": min(v), "max": max(v)} for a, v in lengths.items()},
              "f_t_token_equal_pairs": ft, "unique_primary_images": len(pixels),
              "output_sha256": sha(output.read_bytes()), "seconds": time.perf_counter() - start,
              "limitations": expected["limits"]}
    with summary.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(result, out, indent=2, sort_keys=True)
        out.write("\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", help="Create a fresh protocol before execution")
    p.add_argument("--execute", action="store_true")
    for name in ("protocol", "assets", "upstream", "libero", "cache-dir", "output", "summary"):
        p.add_argument("--" + name)
    a = p.parse_args()
    if a.prepare and not a.execute:
        with Path(a.prepare).open("x", encoding="utf-8", newline="\n") as out:
            json.dump(protocol(), out, indent=2, sort_keys=True)
            out.write("\n")
    elif a.execute and not a.prepare and all(getattr(a, n) for n in
            ("protocol", "assets", "upstream", "libero", "cache_dir", "output", "summary")):
        execute(a)
    else:
        p.error("Use --prepare or --execute with all paths")


if __name__ == "__main__":
    main()
