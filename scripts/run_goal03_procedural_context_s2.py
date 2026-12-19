"""Run the registered procedural S2 study over SSH without writing a remote bundle."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("benchmark", "openvla_bridge", "inventory", "libero_cases", "fast_rua", "procedural_context_s2")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bundle(protocol_path, capture_dir, runtime):
    sys.path.insert(0, str(ROOT / "src"))
    from acaa_goal03.procedural_context_capture import check_protocol
    plan, protocol_hash = check_protocol(protocol_path)
    manifest_raw = (capture_dir / "manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    if manifest["protocol_sha256"] != protocol_hash or manifest["official_initial_states_opened"]:
        raise ValueError("Invalid capture protocol")
    if [r["task"] for r in manifest["records"]] != plan["tasks"]:
        raise ValueError("Unexpected task list")
    images = {}
    for r in manifest["records"]:
        if not r["pair_valid"] or len(r["variants"]) != 2 or r["variants"][0]["hashes"] != r["variants"][1]["hashes"]:
            raise ValueError("Unpaired capture")
        for item in (r["state"], r["variants"][0]["full"], r["variants"][0]["wrist"]):
            if Path(item["file"]).name != item["file"] or sha((capture_dir / item["file"]).read_bytes()) != item["sha256"]:
                raise ValueError("Capture file changed")
        full = r["variants"][0]["full"]
        images[str(r["task"])] = {"png": base64.b64encode((capture_dir / full["file"]).read_bytes()).decode(),
                                   "sha256": full["sha256"]}
    lines = ["import sys, types", "sys.dont_write_bytecode = True",
             "package = types.ModuleType('acaa_goal03')", "package.__path__ = []",
             "sys.modules['acaa_goal03'] = package"]
    for name in MODULES:
        source = (ROOT / "src/acaa_goal03" / (name + ".py")).read_text(encoding="utf-8-sig")
        encoded = base64.b64encode(source.encode()).decode()
        full_name = "acaa_goal03." + name
        lines.extend(["module = types.ModuleType(" + repr(full_name) + ")",
                      "module.__package__ = 'acaa_goal03'",
                      "sys.modules[" + repr(full_name) + "] = module",
                      "exec(__import__('base64').b64decode(" + repr(encoded) + "), module.__dict__)",
                      "setattr(package, " + repr(name) + ", module)"])
    lines.extend(["module.PROTOCOL_DATA = " + repr(plan), "module.PROTOCOL_SHA256 = " + repr(protocol_hash),
                  "module.MANIFEST_DATA = " + repr(manifest), "module.MANIFEST_SHA256 = " + repr(sha(manifest_raw)),
                  "module.IMAGE_DATA = " + repr(images), "module.run(" + repr(runtime) + ")"])
    return base64.b64encode(("\n".join(lines) + "\n").encode())


def main():
    p = argparse.ArgumentParser()
    for name in ("host", "model", "project-root", "peer-parent", "protocol", "capture-dir",
                 "output", "stderr", "run-id"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--gpu-index", type=int, required=True)
    p.add_argument("--reserved-bytes", type=int, required=True)
    p.add_argument("--reserved-uuid", action="append", default=[])
    p.add_argument("--execute", action="store_true")
    p.add_argument("--validate-only", action="store_true")
    a = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", a.host) or a.host.startswith("-"):
        raise ValueError("Invalid host alias")
    if not re.fullmatch(r"g03_[0-9]{8}_[0-9]{6}_[a-z0-9_]+", a.run_id):
        raise ValueError("Invalid run ID")
    output, err = Path(a.output).resolve(), Path(a.stderr).resolve()
    if output.exists() or err.exists() or output == err:
        raise FileExistsError("Use fresh output and stderr paths")
    if os.name == "nt" and any(x.drive.upper() != "D:" for x in (output, err)):
        raise ValueError("Windows outputs must be on D:")
    runtime = {"execute": a.execute, "model": a.model, "project_root": a.project_root,
               "peer_parent": a.peer_parent, "gpu_index": a.gpu_index,
               "reserved_bytes": a.reserved_bytes, "reserved_uuid": a.reserved_uuid}
    payload = bundle(Path(a.protocol), Path(a.capture_dir), runtime)
    if a.validate_only:
        print("Validated capture and source bundle")
        return
    if not a.execute:
        p.error("Execution requires --execute")
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ForwardAgent=no", "-o", "ConnectTimeout=10",
               a.host, "base64 -d -i | python3 -B - " + a.run_id]
    with output.open("xb") as out, err.open("xb") as log:
        try:
            result = subprocess.run(command, input=payload, stdout=out, stderr=log, timeout=3600)
        except subprocess.TimeoutExpired:
            print("SSH timed out. Inspect the remote run ID before any retry.", file=sys.stderr)
            raise SystemExit(124)
    if result.returncode:
        print("Remote run failed. Inspect the run ID and retained logs before retrying.", file=sys.stderr)
        raise SystemExit(result.returncode)
    print("Completed", a.run_id)


if __name__ == "__main__":
    main()
