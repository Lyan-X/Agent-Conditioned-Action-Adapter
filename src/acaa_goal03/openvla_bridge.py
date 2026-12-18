"""Thin OpenVLA-OFT evaluation bridge. Upstream owns all model transformations."""
import argparse
import contextlib
import csv
from collections import deque
import ctypes
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

OFT_COMMIT = "e4287e94541f459edc4feabc4e181f537cd569a8"
TRANSFORMERS_COMMIT = "bc339d9ad707454c0c115970db43c260067c61ab"
LIBERO_COMMIT = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280,
             "libero_goal": 300, "libero_10": 520}


def git_head(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"],
                                   text=True).strip()


def verify_checkpoint(directory, lock):
    """Stream verification of both large LFS files and ordinary Git blobs."""
    root = Path(directory)
    manifest = json.loads(Path(lock).read_text(encoding="utf-8-sig"))
    if manifest["revision"] != "638918f3d1c2e43a39a8a20772bdb8b91835e4b7":
        raise ValueError("Unexpected model revision")
    for item in manifest["files"]:
        path = root / item["name"]
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            raise ValueError("Missing or wrong-sized checkpoint file: " + item["name"])
        digest = hashlib.sha256() if item["sha256"] else hashlib.sha1()
        if not item["sha256"]:
            digest.update(f"blob {item['bytes']}\0".encode("ascii"))
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        expected = item["sha256"] or item["git_blob_sha1"]
        if digest.hexdigest() != expected:
            raise ValueError("Checkpoint hash mismatch: " + item["name"])
    return manifest["revision"]


def prepare_overlay(checkpoint, target, lock):
    """The official local loader may edit config files. Never modify the source."""
    revision = verify_checkpoint(checkpoint, lock)
    source, target = Path(checkpoint).resolve(), Path(target).resolve()
    if target == source or source in target.parents:
        raise ValueError("Overlay must be outside the source checkpoint")
    target.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(Path(lock).read_text(encoding="utf-8-sig"))
    mutable = {"config.json", "modeling_prismatic.py", "configuration_prismatic.py"}
    for item in manifest["files"]:
        name = item["name"]
        if Path(name).name != name:
            raise ValueError("Unexpected nested checkpoint file")
        if name in mutable:
            shutil.copy2(source / name, target / name)
        else:
            (target / name).symlink_to(source / name)
    return revision


def check_storage(project, peer, reserved_bytes, projected_bytes):
    """Read-only size check for the shared 20 GiB ceiling."""
    paths = [Path(project).resolve(), Path(peer).resolve()]
    if paths[0] == paths[1] or paths[0] in paths[1].parents or paths[1] in paths[0].parents:
        raise ValueError("Project roots must be distinct and non-overlapping")
    if reserved_bytes < 0 or projected_bytes < 0:
        raise ValueError("Negative resource reservation")
    sizes = [int(subprocess.check_output(["du", "-sb", str(p)], text=True).split()[0]) for p in paths]
    if sum(sizes) + reserved_bytes + projected_bytes > 20 * 1024 ** 3:
        raise RuntimeError("Combined project storage ceiling would be exceeded")
    return {"project_bytes": sizes[0], "peer_bytes": sizes[1], "reserved_bytes": reserved_bytes,
            "projected_bytes": projected_bytes}


def canonical_pci(value):
    match = re.fullmatch(r"([0-9a-fA-F]+):([0-9a-fA-F]+):([0-9a-fA-F]+)\.([0-7])", value.strip())
    if not match:
        raise ValueError("Invalid PCI address: " + value)
    d, b, s, f = (int(x, 16) for x in match.groups())
    return f"{d:04x}:{b:02x}:{s:02x}.{f:x}"


def egl_pci_devices():
    """Resolve EGL device indices through DRM sysfs. Fail closed if unavailable."""
    lib = ctypes.CDLL("libEGL.so.1")
    lib.eglGetProcAddress.argtypes = [ctypes.c_char_p]
    lib.eglGetProcAddress.restype = ctypes.c_void_p
    query = lib.eglGetProcAddress(b"eglQueryDevicesEXT")
    string = lib.eglGetProcAddress(b"eglQueryDeviceStringEXT")
    if not query or not string:
        raise RuntimeError("EGL device queries are unavailable")
    query_devices = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_int,
                                     ctypes.POINTER(ctypes.c_void_p),
                                     ctypes.POINTER(ctypes.c_int))(query)
    query_string = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)(string)
    count = ctypes.c_int()
    if not query_devices(0, None, ctypes.byref(count)):
        raise RuntimeError("Unable to enumerate EGL devices")
    devices = (ctypes.c_void_p * count.value)()
    if not query_devices(count.value, devices, ctypes.byref(count)):
        raise RuntimeError("Unable to enumerate EGL devices")
    result = {}
    for index, device in enumerate(devices):
        for token in (0x3377, 0x3233):  # DRM render node, then DRM device file
            raw = query_string(device, token)
            if raw:
                node = Path(raw.decode()).name
                sysfs = Path("/sys/class/drm") / node / "device"
                if sysfs.exists():
                    result[index] = canonical_pci(sysfs.resolve().name)
                    break
    return result


def preflight_gpu(index, egl_index, reserved=()):
    """Run immediately before model loading. Require verified physical EGL mapping."""
    command = ["nvidia-smi", "--query-gpu=index,uuid,name,pci.bus_id,memory.used,"
               "memory.total,utilization.gpu", "--format=csv,noheader,nounits"]
    output = subprocess.check_output(command, text=True)
    rows = [list(map(str.strip, row)) for row in csv.reader(output.splitlines())]
    row = next((r for r in rows if int(r[0]) == index), None)
    if not row or "RTX 4090" not in row[2]:
        raise RuntimeError("Selected GPU is not an RTX 4090")
    _, uuid, name, pci, used, total, utilization = row
    if uuid in reserved or int(used) > 256 or int(utilization) > 5:
        raise RuntimeError("Selected GPU is reserved or busy")
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True)
    if uuid in apps:
        raise RuntimeError("Selected GPU has a compute process")
    mapping = egl_pci_devices()
    if mapping.get(egl_index) != canonical_pci(pci):
        raise RuntimeError("EGL device does not map to the selected GPU PCI address")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["EGL_DEVICE_ID"] = str(egl_index)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_index)
    return {"index": index, "uuid": uuid, "name": name, "memory_used_mib": int(used),
            "memory_total_mib": int(total), "utilization": int(utilization), "egl_index": egl_index}


def action_values(action):
    values = [float(x) for x in action]
    if len(values) != 7 or not all(math.isfinite(x) for x in values):
        raise ValueError("Expected seven finite action values")
    return values


class TraceEnv:
    """Transparent environment proxy that records executed actions and state."""
    def __init__(self, env):
        self.env = env
        self.trace = []

    def __getattr__(self, name):
        return getattr(self.env, name)

    def step(self, action):
        values = action_values(action)
        result = self.env.step(action)
        obs, _, done, _ = result
        pos = obs.get("robot0_eef_pos")
        self.trace.append({"action": values, "eef_position": None if pos is None else
                           [float(x) for x in pos], "done": bool(done)})
        return result


def observation_hash(obs):
    digest = hashlib.sha256()
    for key in ("full_image", "wrist_image", "state"):
        digest.update(obs[key].tobytes())
    return digest.hexdigest()


def run_thin(cfg, env, initial_state, text, prepare, infer, process, dummy, max_steps):
    """Independent B1 loop using official preprocessing, inference and action conversion."""
    env.reset()
    obs = env.set_init_state(initial_state)
    for _ in range(cfg.num_steps_wait):
        obs, _, _, _ = env.step(dummy(cfg.model_family))
    queue = deque()
    first_block = first_obs_hash = None
    inference_seconds = 0.0
    for _ in range(max_steps):
        prepared, _ = prepare(obs)
        if not queue:
            if first_obs_hash is None:
                first_obs_hash = observation_hash(prepared)
            start = time.perf_counter()
            actions = list(infer(prepared, text))
            checked = [action_values(a) for a in actions]
            inference_seconds += time.perf_counter() - start
            if len(actions) != cfg.num_open_loop_steps:
                raise ValueError("Unexpected action chunk length")
            if first_block is None:
                first_block = checked
            queue.extend(actions)
        import numpy as np
        action = process(np.asarray(queue.popleft()), cfg.model_family)
        obs, _, done, _ = env.step(action.tolist())
        if done:
            return {"success": True, "first_block": first_block, "first_observation_sha256": first_obs_hash,
                    "inference_seconds": inference_seconds}
    return {"success": False, "first_block": first_block, "first_observation_sha256": first_obs_hash,
            "inference_seconds": inference_seconds}


def run_official(module, cfg, env, initial_state, text, components, resize):
    """Instrument the upstream B0 evaluator without changing its policy or decisions."""
    model, head, proprio, noisy, processor = components
    original_action, original_log = module.get_action, module.log_message
    record = {"first_block": None, "first_observation_sha256": None, "inference_seconds": 0.0}
    errors = []

    def traced_action(*args, **kwargs):
        if record["first_block"] is None:
            record["first_observation_sha256"] = observation_hash(args[2])
        start = time.perf_counter()
        result = original_action(*args, **kwargs)
        record["inference_seconds"] += time.perf_counter() - start
        if record["first_block"] is None:
            record["first_block"] = [action_values(a) for a in result]
        return result

    def traced_log(message, *args, **kwargs):
        if str(message).startswith("Episode error:"):
            errors.append(str(message))
        return original_log(message, *args, **kwargs)

    module.get_action, module.log_message = traced_action, traced_log
    try:
        success, frames = module.run_episode(cfg, env, text, model, resize, processor, head, proprio,
                                             noisy, initial_state)
        del frames
    finally:
        module.get_action, module.log_message = original_action, original_log
    if errors:
        raise RuntimeError(errors[0])
    record["success"] = bool(success)
    return record


def compare_traces(left, right, tolerance=1e-6):
    """First numerical divergence for paired B0/B1 evidence."""
    for i, (a, b) in enumerate(zip(left, right)):
        if any(abs(x-y) > tolerance for x, y in zip(a["action"], b["action"])):
            return {"step": i, "field": "action"}
        pa, pb = a["eef_position"], b["eef_position"]
        if pa is not None and pb is not None and any(abs(x-y) > tolerance for x, y in zip(pa, pb)):
            return {"step": i, "field": "eef_position"}
        if a["done"] != b["done"]:
            return {"step": i, "field": "done"}
    if len(left) != len(right):
        return {"step": min(len(left), len(right)), "field": "length"}
    return None


def main():
    p = argparse.ArgumentParser()
    for name in ("upstream", "transformers-source", "libero-source", "checkpoint", "lock",
                 "overlay", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--project-root", required=True)
    p.add_argument("--peer-project-root", required=True)
    p.add_argument("--reserved-bytes", type=int, required=True)
    p.add_argument("--gpu-index", type=int, required=True)
    p.add_argument("--egl-index", type=int, required=True)
    p.add_argument("--reserved-uuid", action="append", default=[])
    p.add_argument("--suite", choices=tuple(MAX_STEPS), default="libero_spatial")
    p.add_argument("--task-ids", default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--states", default="0,1")
    p.add_argument("--arm", choices=("B0", "B1"), required=True)
    p.add_argument("--execute", action="store_true", help="Require explicit resource allocation before use")
    a = p.parse_args()
    if not a.execute:
        p.error("Execution requires an authorized deployment and --execute")
    for name in ("upstream", "transformers_source", "libero_source", "checkpoint", "lock",
                 "overlay", "output", "project_root", "peer_project_root"):
        setattr(a, name, str(Path(getattr(a, name)).resolve()))
    own = Path(a.project_root)
    if any(own not in Path(path).parents for path in (a.overlay, a.output)):
        raise ValueError("Overlay and output must be inside the authorized project")
    task_ids = list(map(int, a.task_ids.split(",")))
    states = list(map(int, a.states.split(",")))
    if not task_ids or not states or len(set(task_ids)) != len(task_ids) or len(set(states)) != len(states):
        raise ValueError("Duplicate or empty task and state list")
    if min(task_ids) < 0 or max(task_ids) > 9 or min(states) < 0:
        raise ValueError("Invalid task or state index")
    estimate = 8 * 1024 ** 2 + len(task_ids) * len(states) * (MAX_STEPS[a.suite] + 10) * 2048
    storage = check_storage(a.project_root, a.peer_project_root, a.reserved_bytes, estimate)
    for path, commit in ((a.upstream, OFT_COMMIT), (a.transformers_source, TRANSFORMERS_COMMIT),
                         (a.libero_source, LIBERO_COMMIT)):
        if git_head(path) != commit:
            raise ValueError("Unpinned upstream source")
    if Path(a.output).exists() or Path(a.overlay).exists():
        raise ValueError("Output or overlay already exists")
    revision = prepare_overlay(a.checkpoint, a.overlay, a.lock)
    gpu = preflight_gpu(a.gpu_index, a.egl_index, a.reserved_uuid)
    cache = Path(a.overlay) / "_runtime"
    cache.mkdir(exist_ok=False)
    libero_config = cache / "libero"
    libero_config.mkdir()
    base = Path(a.libero_source) / "libero" / "libero"
    if not (base / "bddl_files").is_dir() or not (base / "init_files").is_dir() or not (base / "assets").is_dir():
        raise ValueError("Pinned LIBERO source must include BDDL, initial states and assets")
    paths = {"benchmark_root": str(base), "bddl_files": str(base / "bddl_files"),
             "init_states": str(base / "init_files"), "assets": str(base / "assets"),
             "datasets": str(cache / "datasets")}
    (libero_config / "config.yaml").write_text(json.dumps(paths), encoding="utf-8")
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "PYTHONDONTWRITEBYTECODE": "1", "CUDA_CACHE_DISABLE": "1",
                       "LIBERO_CONFIG_PATH": str(libero_config), "HF_HOME": str(cache / "hf"),
                       "HF_MODULES_CACHE": str(cache / "hf_modules"), "TORCH_HOME": str(cache / "torch"),
                       "XDG_CACHE_HOME": str(cache / "xdg"), "MPLCONFIGDIR": str(cache / "matplotlib"),
                       "WANDB_DISABLED": "true", "TF_FORCE_GPU_ALLOW_GROWTH": "true"})
    # The upstream constants inspect argv for the substring "bridge". Pin LIBERO explicitly.
    sys.argv = ["libero_goal03"]
    upstream = Path(a.upstream).resolve()
    os.chdir(upstream)
    sys.path[:0] = [str(Path(a.transformers_source).resolve() / "src"),
                    str(upstream), str(Path(a.libero_source).resolve())]
    with contextlib.redirect_stdout(sys.stderr):
        constants = importlib.import_module("prismatic.vla.constants")
        if (constants.ROBOT_PLATFORM, constants.NUM_ACTIONS_CHUNK, constants.ACTION_DIM,
                constants.PROPRIO_DIM) != ("LIBERO", 8, 7, 8):
            raise RuntimeError("Incorrect upstream robot platform constants")
        module = importlib.import_module("experiments.robot.libero.run_libero_eval")
        utils = importlib.import_module("experiments.robot.libero.libero_utils")
        benchmark = importlib.import_module("libero.libero.benchmark")
        robot = importlib.import_module("experiments.robot.robot_utils")
        cfg = module.GenerateConfig(pretrained_checkpoint=str(Path(a.overlay).resolve()),
                                    task_suite_name=a.suite)
        module.validate_config(cfg)
        robot.set_seed_everywhere(cfg.seed)
        components = module.initialize_model(cfg)
        suite = benchmark.get_benchmark_dict()[a.suite]()
        resize = robot.get_image_resize_size(cfg)
    model, head, proprio, noisy, processor = components

    def infer(obs, text):
        return robot.get_action(cfg, model, obs, text, processor=processor, action_head=head,
                                proprio_projector=proprio, noisy_action_projector=noisy,
                                use_film=cfg.use_film)

    with open(a.output, "x", encoding="utf-8") as out:
        def write(row):
            out.write(json.dumps(row, ensure_ascii=True) + "\n")
            out.flush()
        write({"type": "session", "arm": a.arm, "model_revision": revision, "source": OFT_COMMIT,
               "transformers_source": TRANSFORMERS_COMMIT, "libero_source": LIBERO_COMMIT,
               "gpu": gpu, "storage_preflight": storage, "suite": a.suite,
               "unnorm_key": str(cfg.unnorm_key)})
        for task_id in map(int, a.task_ids.split(",")):
            task = suite.get_task(task_id)
            states = suite.get_task_init_states(task_id)
            env, text = utils.get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)
            traced = TraceEnv(env)
            try:
                for state_id in map(int, a.states.split(",")):
                    traced.trace = []
                    state = states[state_id]
                    start = time.perf_counter()
                    row = {"type": "episode", "arm": a.arm, "suite": a.suite, "task_id": task_id,
                           "state_id": state_id, "text": text,
                           "initial_state_sha256": hashlib.sha256(state.tobytes()).hexdigest()}
                    try:
                        with contextlib.redirect_stdout(sys.stderr):
                            if a.arm == "B0":
                                result = run_official(module, cfg, traced, state, text, components, resize)
                            else:
                                result = run_thin(cfg, traced, state, text,
                                    lambda obs: module.prepare_observation(obs, resize), infer,
                                    module.process_action, utils.get_libero_dummy_action, MAX_STEPS[a.suite])
                        row.update(result, status="completed")
                    except Exception as exc:
                        row.update(status="error", error=repr(exc), success=False)
                    row.update(seconds=time.perf_counter() - start, trace=traced.trace)
                    write(row)
            finally:
                env.close()


if __name__ == "__main__":
    main()
