"""Fetch only hash-locked OpenVLA-OFT processor assets, never model weights."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

REPOSITORY = "moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10"
REVISION = "638918f3d1c2e43a39a8a20772bdb8b91835e4b7"
FILES = (
    "added_tokens.json", "config.json", "configuration_prismatic.py",
    "dataset_statistics.json", "generation_config.json", "preprocessor_config.json",
    "processing_prismatic.py", "processor_config.json", "special_tokens_map.json",
    "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
)


def verify(data, record):
    if len(data) != record["bytes"]:
        raise ValueError("Size mismatch for " + record["name"])
    sha256 = hashlib.sha256(data).hexdigest()
    git_blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    if record.get("sha256"):
        if sha256 != record["sha256"]:
            raise ValueError("SHA-256 mismatch for " + record["name"])
    elif not record.get("git_blob_sha1") or git_blob != record["git_blob_sha1"]:
        raise ValueError("Git blob mismatch for " + record["name"])
    return sha256


def fetch(lock, output):
    if lock["repository"] != REPOSITORY or lock["revision"] != REVISION:
        raise ValueError("Unexpected model identity")
    records = {r["name"]: r for r in lock["files"]}
    if any(name not in records or records[name]["bytes"] > 3 * 1024**2 for name in FILES):
        raise ValueError("Missing or oversized processor asset")
    output.mkdir(parents=True, exist_ok=False)
    verified = []
    for name in FILES:
        record = records[name]
        url = "https://huggingface.co/" + REPOSITORY + "/resolve/" + REVISION + "/" + name
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read(record["bytes"] + 1)
        digest = verify(data, record)
        with (output / name).open("xb") as f:
            f.write(data)
        verified.append({"name": name, "bytes": len(data), "sha256": digest})
    return {"repository": REPOSITORY, "revision": REVISION, "files": verified,
            "scope": "Processor and tokenizer assets only, no model weights"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lock", required=True)
    p.add_argument("--output-dir", required=True)
    a = p.parse_args()
    lock = json.loads(Path(a.lock).read_text(encoding="utf-8"))
    output = Path(a.output_dir).resolve()
    result = fetch(lock, output)
    with (output / "asset_manifest.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
