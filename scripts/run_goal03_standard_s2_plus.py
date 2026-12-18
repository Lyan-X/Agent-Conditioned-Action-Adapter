"""Check and stream the standard S2 bundle to the authorized server."""
import argparse
import base64
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from acaa_goal03.standard_language import digest, validate_capture
from acaa_goal03.context_runtime import canonical_json_hash

MODULES = ("benchmark", "openvla_bridge", "inventory", "libero_cases", "paired_sim",
           "initial_relations", "telemetry", "context_runtime", "fast_rua", "standard_language", "standard_s2_plus")


def bundle():
    protocol = json.loads((ROOT / "research/goal03_language/STANDARD_S2_PLUS_PROTOCOL.json").read_text(encoding="utf8"))
    for name, expected in protocol["source_sha256_lf"].items():
        if digest((ROOT / name).read_bytes().replace(b"\r\n", b"\n")) != expected:
            raise ValueError("Source changed after preregistration: " + name)
    folder = ROOT / "research/goal03_language/figures/standard_capture_001"
    manifest = json.loads((folder / "capture.json").read_text(encoding="utf8"))
    rows = validate_capture(manifest)
    if canonical_json_hash(manifest) != protocol["capture_sha256"]:
        raise ValueError("Capture manifest changed")
    images = {}
    for row in rows.values():
        raw = (folder / row["file"]).read_bytes()
        if digest(raw) != row["image_sha256"]:
            raise ValueError("Capture image changed")
        images[row["file"]] = base64.b64encode(raw).decode()
    lines = ["import sys,types", "sys.dont_write_bytecode=True",
             "package=types.ModuleType('acaa_goal03')", "package.__path__=[]",
             "sys.modules['acaa_goal03']=package"]
    for name in MODULES:
        source = (ROOT / "src/acaa_goal03" / (name + ".py")).read_bytes().replace(b"\r\n", b"\n")
        full = "acaa_goal03." + name
        lines += ["module=types.ModuleType(" + repr(full) + ")", "module.__package__='acaa_goal03'",
                  "sys.modules[" + repr(full) + "]=module",
                  "exec(__import__('base64').b64decode(" + repr(base64.b64encode(source).decode()) + "),module.__dict__)",
                  "setattr(package," + repr(name) + ",module)"]
    lines += ["module.CAPTURE_DATA=" + repr({"manifest": manifest, "images": images}), "module.main()"]
    return base64.b64encode(("\n".join(lines) + "\n").encode()) + b"\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--execute", action="store_true")
    for name in ("server", "python-path", "model", "project-root", "peer-project-root", "run-name"):
        p.add_argument("--" + name)
    for name in ("reserved-bytes", "gpu-index", "egl-index"):
        p.add_argument("--" + name, type=int)
    p.add_argument("--reserved-uuid", action="append", default=[])
    a = p.parse_args()
    payload = bundle()
    if a.check_only and not a.execute:
        print("Verified bundle", len(payload), hashlib.sha256(payload).hexdigest())
        return
    if not a.execute or any(getattr(a, x) is None for x in ("server", "python_path", "model", "project_root",
            "peer_project_root", "run_name", "reserved_bytes", "gpu_index", "egl_index")):
        p.error("Execution requires all resource arguments and --execute")
    if not re.fullmatch(r"[A-Za-z0-9_.@][A-Za-z0-9_.@-]*", a.server):
        p.error("Invalid SSH host")
    if not re.fullmatch(r"g03_[A-Za-z0-9_]+", a.run_name):
        p.error("Invalid run name")
    if any(not PurePosixPath(x).is_absolute() or ".." in PurePosixPath(x).parts
           for x in (a.python_path, a.model, a.project_root, a.peer_project_root)):
        p.error("Use absolute remote paths")
    if min(a.reserved_bytes, a.gpu_index, a.egl_index) < 0:
        p.error("Negative resource arguments")
    cmd = ["env", "PYTHONDONTWRITEBYTECODE=1", "CUDA_CACHE_DISABLE=1", "HF_HUB_OFFLINE=1",
           "TRANSFORMERS_OFFLINE=1", a.python_path, "-B", "-c",
           "import base64,sys;exec(compile(base64.b64decode(sys.stdin.buffer.read()),'<goal03>','exec'))",
           "--model", a.model, "--project-root", a.project_root, "--peer-project-root", a.peer_project_root,
           "--reserved-bytes", str(a.reserved_bytes), "--gpu-index", str(a.gpu_index),
           "--egl-index", str(a.egl_index), "--execute"]
    for uuid in a.reserved_uuid:
        cmd.extend(["--reserved-uuid", uuid])
    output = ROOT / "research/goal03_language/runs" / (a.run_name + ".jsonl")
    log = ROOT / ".tmp" / (a.run_name + ".private.stderr.log")
    with output.open("xb") as out, log.open("xb") as err:
        result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", a.server,
                                 shlex.join(cmd)], input=payload, stdout=out, stderr=err)
    print("Run", a.run_name, "exit", result.returncode)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
