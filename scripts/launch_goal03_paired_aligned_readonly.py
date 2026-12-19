"""Run the registered paired S2 experiment with a read-only server filesystem."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import subprocess
import zlib

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "src/acaa_goal03/paired_aligned_readonly_runtime.py"

# The outer process only constructs a mount namespace and forwards stdin.
# Ordinary files remain read-only. Only NVIDIA and optional DRM device nodes
# are bound writable for the selected GPU's driver.
OUTER = r"""
import glob, os, subprocess, sys
INNER = "import json,sys,zlib;p=json.loads(zlib.decompress(sys.stdin.buffer.read()));g={};exec(compile(p['program'],'registered_readonly_runtime','exec'),g);g['main'](p)"
def sandbox_command(executable, exists, isdir, devices):
    args = ["bwrap", "--die-with-parent", "--unshare-net", "--ro-bind", "/", "/",
            "--ro-bind", "/dev", "/dev", "--proc", "/proc"]
    if exists("/dev/shm"):
        args.extend(["--ro-bind", "/dev/shm", "/dev/shm"])
    required = ["/dev/nvidiactl", "/dev/nvidia-uvm"]
    if not all(exists(p) for p in required) or not devices:
        raise RuntimeError("Required NVIDIA devices unavailable")
    # These character devices are needed by PyTorch and standard libraries.
    # Binding them permits kernel device I/O and exposes no disk-backed files.
    for p in ("/dev/null", "/dev/urandom", "/dev/random", "/dev/zero"):
        if not exists(p):
            raise RuntimeError("Required standard character device unavailable: " + p)
        args.extend(["--dev-bind", p, p])
    for p in sorted(set(devices + required + ["/dev/nvidia-uvm-tools"])):
        if exists(p):
            args.extend(["--dev-bind", p, p])
    if isdir("/dev/dri"):
        args.extend(["--dev-bind", "/dev/dri", "/dev/dri"])
    return args + ["--", executable, "-I", "-B", "-c", INNER]
if __name__ == "__main__":
    data = sys.stdin.buffer.read()
    args = sandbox_command(sys.executable, os.path.exists, os.path.isdir, glob.glob("/dev/nvidia[0-9]*"))
    raise SystemExit(subprocess.run(args, input=data, check=False).returncode)
"""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def command(config):
    remote = shlex.join([config["remote_python"], "-I", "-B", "-c", OUTER])
    return ["ssh", "-o", "BatchMode=yes", "-o", "ForwardAgent=no",
            "-o", "ClearAllForwardings=yes", "-o", "PermitLocalCommand=no",
            "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10",
            "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6",
            config["host"], remote]


def build_payload(config, protocol, bundle):
    base = runpy.run_path(str(ROOT / "scripts/launch_goal03_paired_aligned.py"))
    payload = base["payload_for"](config, "execute", protocol, bundle)
    payload["program"] = RUNTIME.read_text(encoding="utf-8-sig")
    payload["rpc_program"] = (ROOT / "src/acaa_goal03/readonly_rpc_memory.py").read_text(encoding="utf-8-sig")
    payload["rpc_sha256"] = sha(payload["rpc_program"].encode())
    payload["config"] = {k: config[k] for k in
                         ("project_root", "peer_project_root", "model", "reserved_bytes", "reserved_uuids")}
    return payload


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(value, out, indent=2, sort_keys=True)
        out.write("\n")


def main():
    parser = argparse.ArgumentParser()
    for name in ("config", "protocol", "bundle", "output", "stderr", "manifest", "receipt"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        parser.error("Execution requires --execute")
    base = runpy.run_path(str(ROOT / "scripts/launch_goal03_paired_aligned.py"))
    config = base["config_checked"](args.config)
    output, stderr, manifest, receipt = map(base["local_path"],
        (args.output, args.stderr, args.manifest, args.receipt))
    paths = (output, stderr, manifest, receipt)
    if len(set(paths)) != 4 or any(p.exists() for p in paths):
        raise FileExistsError("Fresh, distinct local output paths are required")
    payload = build_payload(config, args.protocol, args.bundle)
    data = zlib.compress(json.dumps(payload, separators=(",", ":")).encode())
    now = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
    write_json(manifest, {
        "scope": "Exploratory aligned S2 generation in a read-only server filesystem",
        "run_id": config["run_id"], "started_utc": now(),
        "protocol_sha256": payload["protocol_sha256"],
        "bundle_sha256": sha(Path(args.bundle).read_bytes()),
        "launcher_sha256": sha(Path(__file__).read_bytes()),
        "runtime_sha256_lf": sha(payload["program"].encode()),
        "rpc_adapter_sha256_lf": payload["rpc_sha256"],
        "module_sha256_lf": payload["module_sha256"],
        "gpu_selection": "Live idle RTX 4090 preflight, identity recorded in session output",
    })
    with output.open("xb") as out, stderr.open("xb") as err:
        result = subprocess.run(command(config), input=data, stdout=out, stderr=err, check=False)
    write_json(receipt, {"finished_utc": now(), "exit_code": result.returncode,
                         "output_bytes": output.stat().st_size,
                         "output_sha256": sha(output.read_bytes()),
                         "stderr_sha256": sha(stderr.read_bytes())})
    print(json.dumps({"exit_code": result.returncode, "output_bytes": output.stat().st_size}))
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
