"""Read-only, offline verification of the pinned OpenVLA-OFT joint checkpoint.

The manifest must be obtained and reviewed independently. This program checks
local bytes against it and never downloads, edits, or loads model code.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import stat
import sys

REPO_ID = "moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10"
REVISION = "638918f3d1c2e43a39a8a20772bdb8b91835e4b7"
SHARDS = tuple("model-%05d-of-00004.safetensors" % i for i in range(1, 5))
# SHA-256 values from the pinned Hugging Face file pages, not Xet hashes.
PINNED_LFS_SHA256 = {
    "action_head--300000_checkpoint.pt": "f9647226ca9a1ee64ff8ed1ec380c89110afc6fc2bf6d0ae463cc4023165b4dc",
    "model-00001-of-00004.safetensors": "8b30a7951e68703e1731957190d9f1d6e1eaa82f05b53909608eb0510875b11d",
    "model-00002-of-00004.safetensors": "af4773166950ddda1da6b3c5367796a52e7d5e7216f97041d9ad0721a25e53fe",
    "model-00003-of-00004.safetensors": "5a62791dd46ec4a85b353920aa07eff3582ceb5e9b6b853ad0f38de36fcab75d",
    "model-00004-of-00004.safetensors": "a877e3fece1feafb80f59f91585ce04379ee39e2bf9a25cb7b4acf237e896e60",
    "proprio_projector--300000_checkpoint.pt": "1792c6e19381d3c7c814e2d49836a855d3a38b0693919416f52b3c5af39505c8"
}
REQUIRED = frozenset(SHARDS + (
    "config.json", "configuration_prismatic.py", "modeling_prismatic.py",
    "processing_prismatic.py", "model.safetensors.index.json",
    "action_head--300000_checkpoint.pt", "proprio_projector--300000_checkpoint.pt",
    "dataset_statistics.json", "preprocessor_config.json", "processor_config.json",
    "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
    "special_tokens_map.json", "added_tokens.json",
))
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
AUXILIARY_FILES = frozenset({
    "lora_adapter/README.md", "lora_adapter/adapter_config.json",
    "lora_adapter/adapter_model.safetensors",
})
DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8,
    "F8_E4M3": 1, "F8_E5M2": 1,
}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def parse_json(data):
    return json.loads(data, object_pairs_hook=unique_object)


def valid_filename(name):
    return isinstance(name, str) and (
        bool(re.fullmatch(r"[A-Za-z0-9._-]+", name)) and name not in (".", "..")
        or name in AUXILIARY_FILES)


def local_file(root, name):
    if not valid_filename(name):
        raise ValueError("Invalid checkpoint filename")
    try:
        if name in AUXILIARY_FILES:
            parent = (root / "lora_adapter").lstat()
            if (not stat.S_ISDIR(parent.st_mode) or stat.S_ISLNK(parent.st_mode)
                    or getattr(parent, "st_file_attributes", 0)
                    & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)):
                raise ValueError("Linked or invalid checkpoint directory")
        entry = root / name
        info = entry.lstat()
        if (stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0)
                & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
                or not stat.S_ISREG(info.st_mode)):
            raise ValueError("Linked or non-regular checkpoint file: " + name)
        path = entry.resolve(strict=True)
        if root not in path.parents or not path.is_file():
            raise ValueError("Checkpoint file outside root or not regular: " + name)
        return path
    except OSError as exc:
        raise ValueError("Missing or inaccessible checkpoint file: " + name) from exc


def validate_inventory(root, files):
    """Do not let model loaders discover files outside the verified manifest."""
    if any(not valid_filename(name) for name in files):
        raise ValueError("Invalid checkpoint filename")
    actual = set()
    for entry in root.iterdir():
        if entry.name == "lora_adapter":
            info = entry.lstat()
            if (not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode)
                    or getattr(info, "st_file_attributes", 0)
                    & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)):
                raise ValueError("Linked or invalid checkpoint directory")
            actual.update("lora_adapter/" + child.name for child in entry.iterdir())
        else:
            actual.add(entry.name)
    if actual != set(files):
        raise ValueError("Checkpoint directory differs from manifest")


def fingerprint(path):
    digest = hashlib.sha256()
    before = path.stat()
    count = 0
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
            count += len(block)
    after = path.stat()
    signature = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
    if signature(before) != signature(after) or count != before.st_size:
        raise ValueError("Checkpoint changed during verification")
    return count, digest.hexdigest()


def shard_tensors(path):
    size = path.stat().st_size
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("Invalid safetensors header prefix")
        length = int.from_bytes(prefix, "little")
        if length <= 1 or length > 16 * 1024 * 1024 or length > size - 8:
            raise ValueError("Invalid safetensors header length")
        header = parse_json(stream.read(length))
    if not isinstance(header, dict):
        raise ValueError("Invalid safetensors header")
    payload_size = size - 8 - length
    names = set()
    ranges = []
    for name, tensor in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(tensor, dict) or tensor.get("dtype") not in DTYPE_BYTES:
            raise ValueError("Invalid or unsupported tensor dtype")
        shape, offsets = tensor.get("shape"), tensor.get("data_offsets")
        if (not isinstance(shape, list) or
                any(type(n) is not int or n < 0 for n in shape) or
                not isinstance(offsets, list) or len(offsets) != 2 or
                any(type(n) is not int for n in offsets)):
            raise ValueError("Invalid tensor shape or offsets")
        start, end = offsets
        elements = math.prod(shape)
        if not 0 <= start <= end <= payload_size:
            raise ValueError("Tensor offset outside shard")
        if end - start != elements * DTYPE_BYTES[tensor["dtype"]]:
            raise ValueError("Tensor size does not match shape and dtype")
        if end > start:
            ranges.append((start, end))
        names.add(name)
    ranges.sort()
    if any(left[1] > right[0] for left, right in zip(ranges, ranges[1:])):
        raise ValueError("Overlapping tensor offsets")
    if not names:
        raise ValueError("Empty safetensors shard")
    return names


def validate_statistics(stats):
    if not isinstance(stats, dict):
        raise ValueError("Invalid dataset statistics")
    for suite in SUITES:
        key = suite if suite in stats else suite + "_no_noops"
        entry = stats.get(key)
        if not isinstance(entry, dict):
            raise ValueError("Missing suite statistics: " + suite)
        for field, dimension in (("action", 7), ("proprio", 8)):
            values = entry.get(field)
            if not isinstance(values, dict):
                raise ValueError("Missing statistics: " + suite + "/" + field)
            for bound in ("q01", "q99"):
                data = values.get(bound)
                if (not isinstance(data, list) or len(data) != dimension or
                        any(type(n) not in (int, float) or not math.isfinite(n) for n in data)):
                    raise ValueError("Invalid statistics: " + suite + "/" + field)
            if any(lo > hi for lo, hi in zip(values["q01"], values["q99"])):
                raise ValueError("Reversed statistics bounds")
            mask = values.get("mask")
            if mask is not None and (not isinstance(mask, list) or len(mask) != dimension or
                                     any(type(v) is not bool for v in mask)):
                raise ValueError("Invalid statistics mask")


def validate_libero_constants(constants):
    """Check the upstream module after import and before loading a model."""
    normalization = constants.ACTION_PROPRIO_NORMALIZATION_TYPE
    normalization = getattr(normalization, "value", normalization)
    actual = (constants.NUM_ACTIONS_CHUNK, constants.ACTION_DIM,
              constants.PROPRIO_DIM, normalization)
    if actual != (8, 7, 8, "bounds_q99"):
        raise ValueError("Unexpected OpenVLA-OFT LIBERO runtime constants")


def validate_auto_maps(paths):
    expected = {
        "config.json": {
            "AutoConfig": "configuration_prismatic.OpenVLAConfig",
            "AutoModelForVision2Seq": "modeling_prismatic.OpenVLAForActionPrediction",
        },
        "processor_config.json": {"AutoProcessor": "processing_prismatic.PrismaticProcessor"},
        "tokenizer_config.json": {"AutoProcessor": "processing_prismatic.PrismaticProcessor"},
        "preprocessor_config.json": {
            "AutoImageProcessor": "processing_prismatic.PrismaticImageProcessor",
            "AutoProcessor": "processing_prismatic.PrismaticProcessor",
        },
    }
    for name, mapping in expected.items():
        config = parse_json(paths[name].read_bytes())
        if not isinstance(config, dict) or config.get("auto_map") != mapping:
            raise ValueError("Unexpected custom-code mapping: " + name)


def audit(root, manifest):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Checkpoint root is not a directory")
    if manifest.get("repo_id") != REPO_ID or manifest.get("revision") != REVISION:
        raise ValueError("Manifest does not match pinned checkpoint")
    files = manifest.get("files")
    if not isinstance(files, dict) or not REQUIRED.issubset(files):
        raise ValueError("Manifest lacks required checkpoint files")
    validate_inventory(root, files)
    for name, digest in PINNED_LFS_SHA256.items():
        if not isinstance(files.get(name), dict) or files[name].get("sha256") != digest:
            raise ValueError("Pinned weight hash mismatch: " + name)
    paths = {}
    total = 0
    for name, expected in sorted(files.items()):
        if (not isinstance(expected, dict) or type(expected.get("size")) is not int or
                expected["size"] < 0 or not isinstance(expected.get("sha256"), str) or
                not re.fullmatch(r"[0-9a-f]{64}", expected["sha256"])):
            raise ValueError("Invalid manifest entry")
        path = local_file(root, name)
        if path.stat().st_size != expected["size"]:
            raise ValueError("Checkpoint size mismatch: " + name)
        size, digest = fingerprint(path)
        if digest != expected["sha256"]:
            raise ValueError("Checkpoint hash mismatch: " + name)
        paths[name] = path
        total += size
    config = parse_json(paths["config.json"].read_bytes())
    if config.get("model_type") != "openvla":
        raise ValueError("Unexpected model type")
    validate_auto_maps(paths)
    validate_statistics(parse_json(paths["dataset_statistics.json"].read_bytes()))
    index = parse_json(paths["model.safetensors.index.json"].read_bytes())
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or set(weight_map.values()) != set(SHARDS):
        raise ValueError("Invalid shard index")
    actual = {}
    for shard in SHARDS:
        for name in shard_tensors(paths[shard]):
            if name in actual:
                raise ValueError("Tensor repeated across shards")
            actual[name] = shard
    if actual != weight_map:
        raise ValueError("Tensor index does not match shard headers")
    return {"repo_id": REPO_ID, "revision": REVISION, "verified_files": len(paths),
            "verified_bytes": total, "verified_tensors": len(actual),
            "suite_statistics": list(SUITES), "model_loaded": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()
    try:
        manifest = parse_json(Path(args.manifest).read_bytes())
        result = audit(args.root, manifest)
    except (OSError, ValueError, TypeError, AttributeError, OverflowError) as exc:
        print("Checkpoint audit failed: " + type(exc).__name__, file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
