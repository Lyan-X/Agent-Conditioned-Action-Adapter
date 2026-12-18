"""Run the preregistered S2 pilot over SSH without deploying server files."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess

from bundle_goal03_skill_format_grid import bundle


def checked_bundle(root):
    protocol = json.loads((root / "research/goal03_language/S2_FORMAT_GRID_PROTOCOL.json").read_text(encoding="utf8"))
    for name, expected in protocol["source_sha256_lf"].items():
        data = (root / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Source changed after preregistration: " + name)
    capture = json.loads((root / "research/goal03_language/figures/cross_skill_capture_001/capture.json").read_text(encoding="utf8"))
    if {r["skill"]: r["image_sha256"] for r in capture["records"]} != protocol["image_sha256"]:
        raise ValueError("Capture changed after preregistration")
    return bundle(root)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--execute", action="store_true")
    for name in ("server", "python-path", "model-path", "project-root", "peer-project-root"):
        p.add_argument("--" + name)
    for name in ("reserved-bytes", "gpu-index", "egl-index"):
        p.add_argument("--" + name, type=int)
    p.add_argument("--reserved-uuid", action="append", default=[])
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    payload = checked_bundle(root)
    if a.check_only and not a.execute:
        print("Verified bundle", len(payload), hashlib.sha256(payload).hexdigest())
        return
    required = (a.server, a.python_path, a.model_path, a.project_root, a.peer_project_root,
                a.reserved_bytes, a.gpu_index, a.egl_index)
    if not a.execute or any(x is None for x in required):
        p.error("Execution requires --execute and all remote resource arguments")
    if not re.fullmatch(r"[A-Za-z0-9_.@][A-Za-z0-9_.@-]*", a.server):
        p.error("Invalid SSH host")
    paths = (a.python_path, a.model_path, a.project_root, a.peer_project_root)
    if any(not x.startswith("/") or ".." in Path(x).parts for x in paths):
        p.error("Use absolute remote paths")
    if min(a.reserved_bytes, a.gpu_index, a.egl_index) < 0:
        p.error("Resource arguments must be nonnegative")
    command = ["env", "PYTHONDONTWRITEBYTECODE=1", "CUDA_CACHE_DISABLE=1", "HF_HUB_OFFLINE=1",
               "TRANSFORMERS_OFFLINE=1", a.python_path, "-B", "-c",
               "import base64,sys;exec(compile(base64.b64decode(sys.stdin.buffer.read()),'<goal03>','exec'))",
               "--model", a.model_path, "--project-root", a.project_root,
               "--peer-project-root", a.peer_project_root, "--reserved-bytes", str(a.reserved_bytes),
               "--gpu-index", str(a.gpu_index), "--egl-index", str(a.egl_index), "--execute"]
    for uuid in a.reserved_uuid:
        command.extend(["--reserved-uuid", uuid])
    stamp = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
    name = "g03_" + stamp + "_s2_format_grid_repeat"
    output = root / "research/goal03_language/runs" / (name + ".jsonl")
    log = root / ".tmp" / (name + ".stderr.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    print("Starting", name, flush=True)
    with output.open("xb") as out, log.open("xb") as err:
        result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                                 a.server, shlex.join(command)], input=payload, stdout=out, stderr=err)
    print("Finished", name, "exit", result.returncode, flush=True)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
