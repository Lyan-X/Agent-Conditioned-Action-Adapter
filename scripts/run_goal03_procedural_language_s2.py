"""Run the registered procedural S2 study over SSH without writing a remote bundle."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("benchmark", "openvla_bridge", "inventory", "libero_cases", "fast_rua", "procedural_language_s2")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build_inputs(plan, protocol_hash, capture_dir, diagnosis_dir):
    capture_raw = (capture_dir / "manifest.json").read_bytes()
    diagnosis_raw = (diagnosis_dir / "diagnosis.json").read_bytes()
    if sha(capture_raw) != plan["capture_sha256"] or sha(diagnosis_raw) != plan["diagnosis_sha256"]:
        raise ValueError("Changed retained evidence")
    capture, diagnosis = json.loads(capture_raw), json.loads(diagnosis_raw)
    if capture["official_initial_states_opened"] or diagnosis["capture_manifest_sha256"] != sha(capture_raw):
        raise ValueError("Unexpected evidence scope")
    if [r["task"] for r in capture["records"]] != plan["tasks"] or [r["task"] for r in diagnosis["records"]] != plan["tasks"]:
        raise ValueError("Unexpected task list")
    records, images = [], {}
    def read_item(directory, item):
        if Path(item["file"]).name != item["file"]:
            raise ValueError("Invalid evidence path")
        raw = (directory / item["file"]).read_bytes()
        if sha(raw) != item["sha256"]:
            raise ValueError("Changed evidence file")
        return raw
    for r, d, valid in zip(capture["records"], diagnosis["records"], plan["original_pair_valid"]):
        if r["pair_valid"] is not valid or d["original_pair_valid"] is not valid:
            raise ValueError("Changed original validity")
        read_item(capture_dir, r["state"])
        if valid:
            variants = r["variants"]
            if len(variants) != 2 or variants[0]["hashes"] != variants[1]["hashes"]:
                raise ValueError("Changed valid pair")
            if variants[0]["hashes"]["stabilized_state"] != d["stabilized_state_sha256"]:
                raise ValueError("Diagnostic replay differs")
            read_item(capture_dir, variants[0]["wrist"])
            item = variants[0]["full"]
            raw = read_item(capture_dir, item)
            pixels = item["pixels_sha256"]
        else:
            if r.get("error_type") != "ValueError" or "Invalid native initial target relation" not in r.get("error", ""):
                raise ValueError("Unexpected original failure")
            item = d["diagnostic_image"]
            raw = read_item(diagnosis_dir, item)
            pixels = None
        records.append({"task": r["task"], "seed": r["seed"], "layout": r["layout"],
                        "physical_pair_valid": valid, "image_sha256": sha(raw),
                        "full_pixels": pixels, "stabilized_state_sha256": d["stabilized_state_sha256"]})
        images[str(r["task"])] = {"png": base64.b64encode(raw).decode(), "sha256": sha(raw)}
    manifest = {"protocol_sha256": protocol_hash, "official_initial_states_opened": False,
                "capture_sha256": sha(capture_raw), "diagnosis_sha256": sha(diagnosis_raw), "records": records}
    return manifest, images


def bundle(protocol_path, capture_dir, diagnosis_dir, runtime):
    sys.path.insert(0, str(ROOT / "src"))
    from acaa_goal03.procedural_context_capture import check_protocol
    plan, protocol_hash = check_protocol(protocol_path)
    manifest, images = build_inputs(plan, protocol_hash, capture_dir, diagnosis_dir)
    manifest_raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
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
    for name in ("host", "python-path", "model", "project-root", "peer-parent", "protocol", "capture-dir",
                 "diagnosis-dir", "output", "stderr", "run-id"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--gpu-index", type=int, required=True)
    p.add_argument("--reserved-bytes", type=int, required=True)
    p.add_argument("--reserved-uuid", action="append", default=[])
    p.add_argument("--execute", action="store_true")
    p.add_argument("--validate-only", action="store_true")
    a = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", a.host) or a.host.startswith("-"):
        raise ValueError("Invalid host alias")
    if not re.fullmatch(r"/[A-Za-z0-9/_.-]+", a.python_path) or ".." in a.python_path.split("/"):
        raise ValueError("Invalid remote Python path")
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
    payload = bundle(Path(a.protocol), Path(a.capture_dir), Path(a.diagnosis_dir), runtime)
    if a.validate_only:
        print("Validated capture and source bundle")
        return
    if not a.execute:
        p.error("Execution requires --execute")
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ForwardAgent=no", "-o", "ConnectTimeout=10",
               a.host, "base64 -d -i | " + shlex.quote(a.python_path) + " -B - " + a.run_id]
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
