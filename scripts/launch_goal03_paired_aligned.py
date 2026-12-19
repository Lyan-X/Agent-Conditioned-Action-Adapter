"""Launch the registered aligned S2 experiment on the authorized server.

Private connection paths are supplied in a local configuration file.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import zlib

from acaa_goal03.paired_context_s2_aligned import validate_bundle, verify_code

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("benchmark", "fast_rua", "openvla_bridge", "skill_contexts",
           "paired_context_common", "paired_context_s2")
PROJECTED = 8 * 1024 ** 2

REMOTE = r"""
import csv, datetime, hashlib, json, os, pathlib, re, subprocess, sys, time, types
sys.dont_write_bytecode = True
c = payload["config"]
own = pathlib.Path(c["project_root"]).resolve(strict=True)
peer = pathlib.PurePosixPath(c["peer_project_root"])
model = pathlib.Path(c["model"]).resolve(strict=True)
if own not in model.parents or not peer.is_absolute() or ".." in peer.parts:
    raise ValueError("Invalid authorized project or model")
run_id = c["run_id"]
if not re.fullmatch(r"g03_[0-9]{8}_[0-9]{6}_paired_aligned_s2_[a-z0-9_]+", run_id):
    raise ValueError("Invalid run identifier")

package = types.ModuleType("acaa_goal03")
package.__path__ = []
sys.modules["acaa_goal03"] = package
for name in payload["module_order"]:
    text = payload["modules"][name]
    digest = hashlib.sha256(text.encode()).hexdigest()
    if digest != payload["module_sha256"][name]:
        raise ValueError("Module hash mismatch")
    full = "acaa_goal03." + name
    module = types.ModuleType(full)
    module.__package__ = "acaa_goal03"
    module.__file__ = "<registered>/" + name + ".py"
    sys.modules[full] = module
    setattr(package, name, module)
    exec(compile(text, module.__file__, "exec"), module.__dict__)

bridge = sys.modules["acaa_goal03.openvla_bridge"]
runner = sys.modules["acaa_goal03.paired_context_s2"]
reserved = c.get("reserved_uuids", [])
limit = 20 * 1024 ** 3

def size(path):
    return int(subprocess.check_output(["du", "-sb", "--", str(path)], text=True).split()[0])

def snapshot():
    a, b = size(own), size(peer)
    import shutil
    return {"own_bytes": a, "peer_bytes": b, "filesystem_free_bytes": shutil.disk_usage(own).free,
            "headroom_after_reservation_bytes": limit - a - b - c["reserved_bytes"]}

def candidates():
    output = subprocess.check_output(["nvidia-smi",
        "--query-gpu=index,uuid,name,pci.bus_id,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True)
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
        "--format=csv,noheader,nounits"], text=True)
    busy = {line.split(",")[0].strip() for line in apps.splitlines() if line.strip()}
    mapping = bridge.egl_pci_devices()
    result = []
    for row in csv.reader(output.splitlines()):
        index, uuid, name, pci, used, total, util = [v.strip() for v in row]
        if ("RTX 4090" not in name or uuid in reserved or uuid in busy or
                int(used) > 256 or int(util) > 5):
            continue
        for egl, address in mapping.items():
            if address == bridge.canonical_pci(pci):
                result.append({"index": int(index), "egl_index": egl, "uuid": uuid,
                               "used_mib": int(used), "total_mib": int(total), "utilization": int(util)})
    return sorted(result, key=lambda x: (x["index"], x["egl_index"]))

def public_gpu(gpu):
    return {**{k: v for k, v in gpu.items() if k != "uuid"},
            "uuid_sha256": hashlib.sha256(gpu["uuid"].encode()).hexdigest()}

runs = (own / "runs").resolve()
if own not in runs.parents:
    raise ValueError("Run directory escapes project")
run = runs / run_id
if run.is_symlink() or runs not in run.resolve().parents:
    raise ValueError("Run path escapes project")
if payload["mode"] == "probe":
    print(json.dumps({"storage": snapshot(), "projected_bytes": payload["projected_bytes"],
                      "eligible_gpus": [public_gpu(g) for g in candidates()],
                      "run_exists": run.exists(), "scope": "Read-only preflight"}))
    sys.exit(0)
if payload["mode"] == "postflight":
    started = json.loads((run / "started.json").read_text()) if (run / "started.json").is_file() else {}
    selected = started.get("gpu", {}).get("uuid_sha256")
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
        "--format=csv,noheader,nounits"], text=True)
    uuids = [line.split(",")[0].strip() for line in apps.splitlines() if line.strip()]
    count = sum(hashlib.sha256(u.encode()).hexdigest() == selected for u in uuids) if selected else None
    print(json.dumps({"storage": snapshot(), "started": bool(started),
                      "finished": (run / "finished.json").is_file(),
                      "failed": (run / "failed.json").is_file(),
                      "selected_gpu_compute_process_count": count,
                      "run_bytes": size(run) if run.is_dir() else 0}))
    sys.exit(0)
if payload["mode"] != "execute":
    raise ValueError("Unknown mode")
storage = bridge.check_storage(str(own), str(peer), c["reserved_bytes"], payload["projected_bytes"])
if snapshot()["filesystem_free_bytes"] < payload["projected_bytes"]:
    raise RuntimeError("Insufficient physical space")
available = candidates()
if not available:
    raise RuntimeError("No verified idle 4090 with matching EGL")
gpu = available[0]
bridge.preflight_gpu(gpu["index"], gpu["egl_index"], reserved)
runs.mkdir(exist_ok=True)
run.mkdir(exist_ok=False)
runtime = run / "runtime"
runtime.mkdir()
tmp = runtime / "tmp"
tmp.mkdir()
os.environ.update(HF_HOME=str(runtime / "hf"), HF_HUB_CACHE=str(runtime / "hub"),
    HF_MODULES_CACHE=str(runtime / "modules"), HF_XET_CACHE=str(runtime / "xet"),
    TORCH_HOME=str(runtime / "torch"), XDG_CACHE_HOME=str(runtime / "xdg"),
    MPLCONFIGDIR=str(runtime / "matplotlib"), NUMBA_CACHE_DIR=str(runtime / "numba"),
    TMPDIR=str(tmp), TEMP=str(tmp), TMP=str(tmp), PYTHONDONTWRITEBYTECODE="1",
    HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_CACHE_DISABLE="1",
    TOKENIZERS_PARALLELISM="false", WANDB_DISABLED="true", OMP_NUM_THREADS="1")
def status(name, values):
    with (run / name).open("x", encoding="utf-8") as f:
        json.dump(values, f, sort_keys=True)
        f.write("\n")
status("started.json", {"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                       "protocol_sha256": payload["protocol_sha256"], "gpu": public_gpu(gpu),
                       "storage": storage})
runner.CAPTURE_DATA = {(r["skill"], r["seed"]): {"png": r["png"], "image_sha256": r["image_sha256"]}
                       for r in payload["frames"]}
runner.PROTOCOL_SHA256 = payload["protocol_sha256"]
sys.argv = ["paired_context_s2", "--execute", "--model", str(model), "--project-root", str(own),
    "--peer-project-root", str(peer), "--reserved-bytes", str(c["reserved_bytes"]),
    "--gpu-index", str(gpu["index"]), "--egl-index", str(gpu["egl_index"])]
for u in reserved:
    sys.argv.extend(["--reserved-uuid", u])
start = time.perf_counter()
try:
    runner.main()
except BaseException as exc:
    status("failed.json", {"error_type": type(exc).__name__, "run_bytes": size(run)})
    raise
else:
    status("finished.json", {"seconds": time.perf_counter() - start, "run_bytes": size(run),
                            "storage": snapshot()})
"""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def config_checked(path):
    c = read_json(path)
    if not re.fullmatch(r"[A-Za-z0-9._-]+", c["host"]) or c["host"].startswith("-"):
        raise ValueError("Invalid SSH alias")
    for key in ("remote_python", "model", "project_root", "peer_project_root"):
        p = PurePosixPath(c[key])
        if not p.is_absolute() or ".." in p.parts:
            raise ValueError("Invalid absolute server path")
    a, b = PurePosixPath(c["project_root"]), PurePosixPath(c["peer_project_root"])
    if a == b or a in b.parents or b in a.parents or a not in PurePosixPath(c["model"]).parents:
        raise ValueError("Project roots or model scope invalid")
    if c["reserved_bytes"] < 0 or not re.fullmatch(
            r"g03_[0-9]{8}_[0-9]{6}_paired_aligned_s2_[a-z0-9_]+", c["run_id"]):
        raise ValueError("Invalid reservation or run identifier")
    return c


def local_path(path):
    p = Path(path).resolve()
    if os.name == "nt" and p.drive.upper() != "D:":
        raise ValueError("Windows artifacts must be on D:")
    return p


def payload_for(c, mode, protocol, bundle):
    protocol_bytes = Path(protocol).read_bytes()
    plan = json.loads(protocol_bytes)
    verify_code(plan)
    bundle_data = read_json(bundle)
    verified = validate_bundle(plan, bundle_data, protocol_bytes)
    modules = {name: (ROOT / "src/acaa_goal03" / (name + ".py")).read_text(
        encoding="utf-8-sig") for name in MODULES}
    return {"mode": mode, "program": REMOTE, "config": c, "module_order": MODULES,
            "modules": modules, "module_sha256": {k: sha(v.encode()) for k, v in modules.items()},
            "frames": ([{"skill": s, "seed": n, **v} for (s, n), v in verified.items()]
                       if mode == "execute" else []),
            "protocol_sha256": sha(protocol_bytes), "projected_bytes": PROJECTED}


def remote_command(c):
    boot = "import sys,json,zlib; payload=json.loads(zlib.decompress(sys.stdin.buffer.read())); exec(compile(payload['program'],'registered_remote','exec'))"
    return ["ssh", "-o", "BatchMode=yes", "-o", "ForwardAgent=no", "-o", "ConnectTimeout=10",
            "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6", c["host"],
            shlex.join([c["remote_python"], "-B", "-c", boot])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Private local configuration")
    p.add_argument("--protocol", required=True)
    p.add_argument("--bundle", required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    for flag in ("probe", "execute", "postflight"):
        mode.add_argument("--" + flag, action="store_true")
    for name in ("report", "output", "stderr", "launch-manifest"):
        p.add_argument("--" + name)
    a = p.parse_args()
    selected = "execute" if a.execute else "postflight" if a.postflight else "probe"
    c = config_checked(a.config)
    payload = payload_for(c, selected, a.protocol, a.bundle)
    data = zlib.compress(json.dumps(payload, separators=(",", ":")).encode())
    command = remote_command(c)
    if selected != "execute":
        if not a.report or any((a.output, a.stderr, a.launch_manifest)):
            p.error("Probe and postflight require only --report")
        report = local_path(a.report)
        if report.exists():
            raise FileExistsError(report)
        r = subprocess.run(command, input=data, capture_output=True, check=False)
        if r.returncode:
            raise RuntimeError("Remote inspection failed with exit code " + str(r.returncode))
        result = json.loads(r.stdout)
        with report.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(result, f, indent=2, sort_keys=True)
            f.write("\n")
        print(json.dumps(result, sort_keys=True))
        return
    if a.report or not all((a.output, a.stderr, a.launch_manifest)):
        p.error("Execution requires --output, --stderr and --launch-manifest")
    output, stderr, manifest = map(local_path, (a.output, a.stderr, a.launch_manifest))
    if len({output, stderr, manifest}) != 3 or any(p.exists() for p in (output, stderr, manifest)):
        raise FileExistsError("Fresh distinct local output paths required")
    record = {"scope": "Registered aligned S2 run", "run_id": c["run_id"],
              "protocol_sha256": payload["protocol_sha256"],
              "bundle_sha256": sha(Path(a.bundle).read_bytes()),
              "launcher_sha256": sha(Path(__file__).read_bytes()),
              "module_sha256_lf": payload["module_sha256"], "projected_bytes": PROJECTED,
              "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    with manifest.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(record, f, indent=2, sort_keys=True)
        f.write("\n")
    with output.open("xb") as out, stderr.open("xb") as err:
        r = subprocess.run(command, input=data, stdout=out, stderr=err, check=False)
    print(json.dumps({"exit_code": r.returncode, "output_sha256": sha(output.read_bytes())}))
    raise SystemExit(r.returncode)


if __name__ == "__main__":
    main()
