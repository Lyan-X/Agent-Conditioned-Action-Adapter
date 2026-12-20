"""Run the verified OpenVLA bridge with a read-only local checkpoint loader.

The historical bridge and its pinned source files remain unchanged. This
entry point is for the pinned LIBERO L1, two-camera, proprioceptive model.
"""
import argparse
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

from . import oft_checkpoint_audit as audit
from . import oft_readonly_loader as loader
from . import openvla_bridge_guarded as storage_guard

UPSTREAM_EVAL = "experiments.robot.libero.run_libero_eval"
CACHE_KEYS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HOME",
              "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE",
              "HF_MODULES_CACHE")


def require_separate_checkpoint(checkpoint, destination):
    root = Path(checkpoint).resolve(strict=True)
    target = Path(destination).resolve()
    if root == target or root in target.parents or target in root.parents:
        raise ValueError("Output must be separate from the source checkpoint")
    return target


def manifest_from_lock(checkpoint, lock):
    """Verify Git blobs from the reviewed lock before constructing the manifest.

    Large LFS files are verified by the loader's streaming audit. No source
    checkpoint file is modified and no self-generated hash is trusted alone.
    """
    root = Path(checkpoint).resolve(strict=True)
    data = audit.parse_json(Path(lock).read_bytes())
    if data.get("repository") != audit.REPO_ID or data.get("revision") != audit.REVISION:
        raise ValueError("Unexpected checkpoint lock")
    entries = data.get("files")
    if not isinstance(entries, list):
        raise ValueError("Invalid checkpoint lock entries")
    indexed = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Invalid checkpoint lock entry")
        name, size = entry.get("name"), entry.get("bytes")
        sha256, git_sha1 = entry.get("sha256"), entry.get("git_blob_sha1")
        if (not audit.valid_filename(name) or name in indexed or type(size) is not int
                or size < 0 or bool(sha256) == bool(git_sha1)):
            raise ValueError("Invalid or duplicate checkpoint lock entry")
        if sha256 and (not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", sha256)):
            raise ValueError("Invalid LFS hash")
        if git_sha1 and (not isinstance(git_sha1, str) or not re.fullmatch(r"[0-9a-f]{40}", git_sha1)
                         or size > 16 * 1024 ** 2):
            raise ValueError("Invalid or oversized Git blob")
        indexed[name] = entry
    if not audit.REQUIRED.issubset(indexed):
        raise ValueError("Incomplete checkpoint lock")
    audit.validate_inventory(root, indexed)
    files = {}
    for name, entry in indexed.items():
        path = audit.local_file(root, name)
        if path.stat().st_size != entry["bytes"]:
            raise ValueError("Checkpoint size mismatch: " + name)
        digest = entry.get("sha256")
        if not digest:
            content = path.read_bytes()
            header = b"blob " + str(len(content)).encode("ascii") + bytes(1)
            if hashlib.sha1(header + content).hexdigest() != entry["git_blob_sha1"]:
                raise ValueError("Git blob mismatch: " + name)
            digest = hashlib.sha256(content).hexdigest()
        files[name] = {"size": entry["bytes"], "sha256": digest}
    return {"repo_id": audit.REPO_ID, "revision": audit.REVISION, "files": files}


@contextmanager
def isolated_cache(overlay):
    """Set cache locations before importing any Hugging Face libraries."""
    if any(name in sys.modules for name in ("transformers", "huggingface_hub")):
        raise RuntimeError("Run the read-only entry point in a fresh process")
    runtime = Path(overlay).resolve() / "_runtime"
    hub = str(runtime / "hf" / "hub")
    values = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
              "HF_HOME": str(runtime / "hf"), "HF_HUB_CACHE": hub,
              "HUGGINGFACE_HUB_CACHE": hub, "TRANSFORMERS_CACHE": hub,
              "HF_MODULES_CACHE": str(runtime / "hf_modules")}
    old = {key: os.environ.get(key) for key in CACHE_KEYS}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def initialize_readonly(cfg, state, evaluation_module):
    """Match the official initialize_model return contract for LIBERO L1."""
    if (cfg.model_family != "openvla" or not cfg.use_l1_regression
            or cfg.use_diffusion or cfg.use_film or not cfg.use_proprio
            or cfg.num_images_in_input != 2 or cfg.load_in_8bit or cfg.load_in_4bit):
        raise ValueError("Unsupported OpenVLA configuration")
    if state.get("loaded"):
        raise RuntimeError("Repeated model initialization")
    loader.check_upstream_platform(sys.argv)
    loader.check_cache_environment(state["checkpoint"], state["runtime"])
    deps = loader.import_dependencies()
    result = loader.load_offline(state["checkpoint"], state["manifest"],
                                 state["runtime"], cfg.task_suite_name, _deps=deps)
    evaluation_module.check_unnorm_key(cfg, result["model"])
    if cfg.unnorm_key != result["unnorm_key"]:
        raise ValueError("Upstream normalization key mismatch")
    state["loaded"] = True
    return (result["model"], result["action_head"], result["proprio_projector"],
            None, result["processor"])


@contextmanager
def guarded_storage(bridge):
    """Apply the current storage limits throughout the actual launch chain."""
    original = bridge.check_storage
    bridge.check_storage = storage_guard.check_storage
    try:
        yield
    finally:
        bridge.check_storage = original


@contextmanager
def readonly_bridge(bridge):
    """Install hooks only on this bridge instance and restore them on exit."""
    original_prepare, original_importlib = bridge.prepare_overlay, bridge.importlib
    state = {}
    patched = []

    def prepare(checkpoint, target, lock):
        if state:
            raise RuntimeError("Repeated checkpoint preparation")
        target = require_separate_checkpoint(checkpoint, target)
        manifest = manifest_from_lock(checkpoint, lock)
        target.mkdir(parents=True, exist_ok=False)
        state.update(checkpoint=Path(checkpoint).resolve(), manifest=manifest,
                     runtime=target.resolve() / "_runtime")
        return audit.REVISION

    def import_module(name, package=None):
        module = original_importlib.import_module(name, package)
        if name == UPSTREAM_EVAL and not patched:
            original = module.initialize_model
            module.initialize_model = lambda cfg: initialize_readonly(cfg, state, module)
            patched.append((module, original))
        return module

    bridge.prepare_overlay = prepare
    bridge.importlib = SimpleNamespace(import_module=import_module)
    try:
        yield state
    finally:
        for module, original in patched:
            module.initialize_model = original
        bridge.prepare_overlay = original_prepare
        bridge.importlib = original_importlib


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for name in ("overlay", "output", "arm", "checkpoint", "lock"):
        parser.add_argument("--" + name)
    for name in ("gpu-index", "egl-index"):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--reserved-uuid", action="append", default=[])
    args, _ = parser.parse_known_args()
    if "--help" in sys.argv or "-h" in sys.argv:
        from . import verified_openvla
        return verified_openvla.main()
    if not all((args.overlay, args.output, args.arm, args.checkpoint, args.lock)) or args.arm == "CAPTURE":
        raise ValueError("Read-only model entry requires arm, checkpoint, lock, overlay and output")
    if "--execute" not in sys.argv or any(i is None or i < 0 for i in (args.gpu_index, args.egl_index)):
        raise ValueError("Explicit execution and valid GPU and EGL indices are required")
    for destination in (args.overlay, args.output):
        require_separate_checkpoint(args.checkpoint, destination)
    storage_guard.bridge.preflight_gpu(args.gpu_index, args.egl_index, args.reserved_uuid)
    old_cwd, old_path, old_argv = Path.cwd(), sys.path[:], sys.argv[:]
    try:
        with isolated_cache(args.overlay):
            from . import openvla_bridge, verified_openvla
            with guarded_storage(openvla_bridge), readonly_bridge(openvla_bridge):
                verified_openvla.main()
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_path
        sys.argv[:] = old_argv


if __name__ == "__main__":
    main()
