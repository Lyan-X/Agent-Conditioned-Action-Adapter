"""Verify and stream the registered numeric-constraint language experiment."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from acaa_goal03.context_runtime import canonical_json_hash
from acaa_goal03.context_suite import build

PROTOCOL = ROOT / "research/goal03_language/CONSTRAINT_S2_PROTOCOL_V3.json"
MODULES = ("benchmark", "openvla_bridge", "inventory", "libero_cases", "paired_sim",
           "initial_relations", "telemetry", "context_runtime", "fast_rua", "context_suite",
           "context_suite_s2", "context_constraint_s2", "constraint_runtime_shim", "constraint_runtime_memory")


def bundle():
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    for name, expected in protocol["source_sha256_lf"].items():
        data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Source changed after protocol lock: " + name)
    if canonical_json_hash(build()) != protocol["fixture_sha256"]:
        raise ValueError("Fixture changed after protocol lock")
    lines = ["import sys,types", "sys.dont_write_bytecode=True",
             "package=types.ModuleType('acaa_goal03')", "package.__path__=[]",
             "sys.modules['acaa_goal03']=package"]
    for name in MODULES:
        data = (ROOT / "src/acaa_goal03" / (name + ".py")).read_bytes().replace(b"\r\n", b"\n")
        full = "acaa_goal03." + name
        lines += ["module=types.ModuleType(" + repr(full) + ")", "module.__package__='acaa_goal03'",
                  "sys.modules[" + repr(full) + "]=module",
                  "exec(__import__('base64').b64decode(" + repr(base64.b64encode(data).decode()) + "),module.__dict__)",
                  "setattr(package," + repr(name) + ",module)"]
    lines.append("module.main()")
    return base64.b64encode(("\n".join(lines) + "\n").encode()) + b"\n", hashlib.sha256(raw).hexdigest()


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
    payload, digest = bundle()
    if a.check_only and not a.execute:
        print("Verified bundle", len(payload), digest)
        return
    if not a.execute or any(getattr(a, n) is None for n in ("server", "python_path", "model",
            "project_root", "peer_project_root", "run_name", "reserved_bytes", "gpu_index", "egl_index")):
        p.error("Execution requires resource arguments and --execute")
    if not re.fullmatch(r"[A-Za-z0-9_.@][A-Za-z0-9_.@-]*", a.server) or not re.fullmatch(r"g03_[A-Za-z0-9_]+", a.run_name):
        p.error("Invalid host or run name")
    from pathlib import PurePosixPath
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
           "--egl-index", str(a.egl_index), "--protocol-sha256", digest, "--execute"]
    for uuid in a.reserved_uuid:
        cmd += ["--reserved-uuid", uuid]
    output = ROOT / "research/goal03_language/runs" / (a.run_name + ".jsonl")
    log = ROOT / ".tmp" / (a.run_name + ".private.stderr.log")
    with output.open("xb") as out, log.open("xb") as err:
        result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ForwardAgent=no", "-o",
            "ConnectTimeout=10", a.server, shlex.join(cmd)], input=payload, stdout=out, stderr=err)
    print("Run", a.run_name, "exit", result.returncode)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
