"""Download the pinned public Fast-RUA checkpoint into one project-owned directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import urllib.request

REPO = "Haodong082399/Fast-RUA-4B-SFT"
REVISION = "80e4eac50d9a9a63e3c828af3ab6b6ec41c4d101"
WEIGHT_SHA256 = "9df2b14eab3608b60ad6dbdf07471ec4c2b64304561edd988aeeeb713123aab2"
WEIGHT_SIZE = 10350019328
FILES = (
    "README.md", "chat_template.jinja", "config.json", "generation_config.json",
    "processor_config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors",
)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name, out):
    target = out / name
    if target.exists():
        if name == "model.safetensors" and (
            target.stat().st_size != WEIGHT_SIZE or digest(target) != WEIGHT_SHA256
        ):
            raise RuntimeError("Existing weight file failed verification; inspect it before replacing")
        return
    part = target.with_suffix(target.suffix + ".part")
    offset = part.stat().st_size if part.exists() else 0
    url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}?download=true"
    headers = {"User-Agent": "ACAA-research/0.1"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        resumed = offset and response.status == 206
        if offset and not resumed:
            raise RuntimeError(f"Server did not accept resume for {name}; retained partial file")
        mode = "ab" if resumed else "wb"
        count = offset if resumed else 0
        next_report = ((count >> 30) + 1) << 30
        with part.open(mode) as f:
            while True:
                chunk = response.read(8 << 20)
                if not chunk:
                    break
                f.write(chunk)
                count += len(chunk)
                if count >= next_report:
                    print(name, count, "bytes", flush=True)
                    next_report = ((count >> 30) + 1) << 30
    if name == "model.safetensors":
        if part.stat().st_size != WEIGHT_SIZE or digest(part) != WEIGHT_SHA256:
            raise RuntimeError("Downloaded weights failed size or SHA-256 verification")
    os.replace(part, target)
    print("saved", name, target.stat().st_size, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        fetch(name, args.output)
    manifest = {
        "repository": REPO, "revision": REVISION, "license": "apache-2.0",
        "files": {name: {"size": (args.output / name).stat().st_size,
                         "sha256": digest(args.output / name)} for name in FILES},
    }
    (args.output / "acaa_model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
