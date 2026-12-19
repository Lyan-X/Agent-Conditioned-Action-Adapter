"""Execute the registered S2 comparison inside a read-only Linux mount namespace."""
import csv
import hashlib
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import types

MODULES = ("benchmark", "fast_rua", "openvla_bridge", "skill_contexts",
           "paired_context_common", "paired_context_s2")


def require_readonly(paths, statvfs):
    if any(not (statvfs(str(path)).f_flag & 1) for path in paths):
        raise RuntimeError("Read-only mount verification failed")


def install_modules(payload):
    order, modules, hashes = (payload[k] for k in
                              ("module_order", "modules", "module_sha256"))
    if tuple(order) != MODULES or set(modules) != set(MODULES) or set(hashes) != set(MODULES):
        raise ValueError("Unexpected module bundle")
    for name in MODULES:
        if hashlib.sha256(modules[name].encode()).hexdigest() != hashes[name]:
            raise ValueError("Module hash mismatch")
    if "acaa_goal03" in sys.modules:
        raise RuntimeError("Research package was already imported")
    package = types.ModuleType("acaa_goal03")
    package.__path__ = []
    sys.modules[package.__name__] = package
    for name in MODULES:
        full = "acaa_goal03." + name
        module = types.ModuleType(full)
        module.__package__ = "acaa_goal03"
        module.__file__ = "<registered>/" + name + ".py"
        sys.modules[full] = module
        setattr(package, name, module)
        exec(compile(modules[name], module.__file__, "exec"), module.__dict__)
    return sys.modules["acaa_goal03.openvla_bridge"], sys.modules["acaa_goal03.paired_context_s2"]


def select_idle_gpu(bridge, reserved):
    def checked(_index, _egl_index, _reserved):
        rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name,pci.bus_id,"
            "memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
        apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits"], text=True)
        busy = {line.split(",")[0].strip() for line in apps.splitlines() if line.strip()}
        mapping = bridge.egl_pci_devices()
        for row in csv.reader(rows.splitlines()):
            index, uuid, name, pci, used, _total, util = [x.strip() for x in row]
            if ("RTX 4090" not in name or uuid in reserved or uuid in busy
                    or int(used) > 256 or int(util) > 5):
                continue
            for egl, address in mapping.items():
                if address == bridge.canonical_pci(pci):
                    try:
                        return bridge.preflight_gpu(int(index), egl, reserved)
                    except RuntimeError as exc:
                        if "reserved or busy" not in str(exc) and "compute process" not in str(exc):
                            raise
        raise RuntimeError("No verified idle RTX 4090 with matching EGL")
    return checked


def storage_preflight(project, peer, reserved_bytes, projected_bytes):
    paths = [PurePosixPath(project), PurePosixPath(peer)]
    if (any(not p.is_absolute() or ".." in p.parts for p in paths) or paths[0] == paths[1]
            or paths[0] in paths[1].parents or paths[1] in paths[0].parents
            or reserved_bytes < 0 or projected_bytes != 0):
        raise ValueError("Invalid read-only storage request")
    sizes = [int(subprocess.check_output(["du", "-sb", "--", str(p)], text=True).split()[0])
             for p in paths]
    if sum(sizes) + reserved_bytes > 20 * 1024 ** 3:
        raise RuntimeError("Combined project storage ceiling exceeded")
    return dict(project_bytes=sizes[0], peer_bytes=sizes[1], reserved_bytes=reserved_bytes,
                projected_bytes=0)


def main(payload):
    sys.dont_write_bytecode = True
    c = payload["config"]
    own = Path(c["project_root"]).resolve(strict=True)
    model = Path(c["model"]).resolve(strict=True)
    peer = PurePosixPath(c["peer_project_root"])
    if own not in model.parents or not peer.is_absolute() or ".." in peer.parts:
        raise ValueError("Invalid authorized project or model")
    if PurePosixPath(own) == peer or PurePosixPath(own) in peer.parents or peer in PurePosixPath(own).parents:
        raise ValueError("Project roots overlap")
    require_readonly(("/", own, model, "/tmp", "/dev/shm"), os.statvfs)
    home = str(model)
    os.environ.update(
        HF_HOME=home, HF_HUB_CACHE=home, HUGGINGFACE_HUB_CACHE=home,
        TRANSFORMERS_CACHE=home, HF_MODULES_CACHE=home, HF_XET_CACHE=home,
        TORCH_HOME=home, XDG_CACHE_HOME=home, MPLCONFIGDIR=home,
        NUMBA_CACHE_DIR=home, TMPDIR="/tmp", TEMP="/tmp", TMP="/tmp",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1", CUDA_CACHE_DISABLE="1",
        PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false",
        WANDB_DISABLED="true", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
    )
    bridge, runner = install_modules(payload)
    runner.preflight_gpu = select_idle_gpu(bridge, c["reserved_uuids"])
    runner.check_storage = storage_preflight
    runner.CAPTURE_DATA = {(r["skill"], r["seed"]): {"png": r["png"], "image_sha256": r["image_sha256"]}
                           for r in payload["frames"]}
    runner.PROTOCOL_SHA256 = payload["protocol_sha256"]
    sys.argv = ["paired_context_s2", "--execute", "--model", str(model),
                "--project-root", str(own), "--peer-project-root", str(peer),
                "--reserved-bytes", str(c["reserved_bytes"]),
                # The wrapper selects and checks the live GPU at preflight time.
                "--gpu-index", "-1", "--egl-index", "-1"]
    for uuid in c["reserved_uuids"]:
        sys.argv.extend(("--reserved-uuid", uuid))
    source = payload["rpc_program"]
    if hashlib.sha256(source.encode()).hexdigest() != payload["rpc_sha256"]:
        raise ValueError("RPC adapter hash mismatch")
    namespace = {"__name__": "registered_readonly_rpc"}
    exec(compile(source, "<registered>/readonly_rpc_memory.py", "exec"), namespace)
    with namespace["memory_rpc"]() as rpc:
        try:
            runner.main()
        finally:
            import json
            print("In-memory RPC module SHA256 " + json.dumps(rpc.hashes(), sort_keys=True),
                  file=sys.stderr, flush=True)
