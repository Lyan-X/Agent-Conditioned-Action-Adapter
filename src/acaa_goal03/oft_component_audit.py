"""CPU-only checks of the real, hash-locked OFT head and proprio projector.

No VLM backbone, simulator, or real action rollout is run by this audit.
"""
import argparse
import ast
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time
import types

from .oft_assets import REPOSITORY, REVISION, verify
from .oft_components import records_for, verify_file
from .openvla_bridge import OFT_COMMIT, git_head


SOURCE_FILES = (
    "prismatic/vla/constants.py",
    "prismatic/models/action_heads.py",
    "prismatic/models/projectors.py",
    "experiments/robot/openvla_utils.py",
    "prismatic/extern/hf/modeling_prismatic.py",
)


def verify_sources(root, sources=SOURCE_FILES):
    if git_head(root) != OFT_COMMIT:
        raise ValueError("Unexpected upstream commit")
    hashes = {}
    for name in sources:
        tracked = subprocess.check_output(["git", "-C", str(root), "show", OFT_COMMIT + ":" + name])
        local = (root / name).read_bytes()
        if local.replace(b"\r\n", b"\n") != tracked.replace(b"\r\n", b"\n"):
            raise ValueError("Modified upstream source: " + name)
        hashes[name] = hashlib.sha256(tracked).hexdigest()
    return hashes


def upstream_function(path, name, scope, method=False):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = ast.walk(tree) if method else iter(tree.body)
    found = [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(found) != 1 or found[0].decorator_list:
        raise ValueError("Unexpected upstream function: " + name)
    module = ast.Module(body=[found[0]], type_ignores=[])
    future = compile(module, str(path), "exec", flags=__import__("__future__").annotations.compiler_flag)
    exec(future, scope)
    return scope[name]


def load_upstream_components(root):
    # Import the unmodified leaf modules without executing upstream package
    # initializers that require unrelated training and simulator dependencies.
    for name, relative in (("prismatic", "prismatic"),
                           ("prismatic.vla", "prismatic/vla"),
                           ("prismatic.models", "prismatic/models")):
        if name in sys.modules:
            raise ValueError("Unexpected preloaded upstream package: " + name)
        package = types.ModuleType(name)
        package.__path__ = [str(root / relative)]
        package.__package__ = name
        sys.modules[name] = package
    constants = importlib.import_module("prismatic.vla.constants")
    heads = importlib.import_module("prismatic.models.action_heads")
    projectors = importlib.import_module("prismatic.models.projectors")
    return constants, heads, projectors


def load_state(torch, path):
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    cleaned = {}
    for key, value in state.items():
        key = key[7:] if key.startswith("module.") else key
        if key in cleaned or not isinstance(value, torch.Tensor):
            raise ValueError("Invalid component state dictionary")
        cleaned[key] = value
    return cleaned


def tensor_hash(tensor):
    import torch
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.int16).numpy().tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    for arg in ("upstream", "components", "assets", "lock", "output"):
        p.add_argument("--" + arg, required=True)
    a = p.parse_args()
    root, components, assets = (Path(getattr(a, k)).resolve() for k in ("upstream", "components", "assets"))
    output = Path(a.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    lock = json.loads(Path(a.lock).read_text(encoding="utf-8"))
    records = records_for(lock)
    asset_records = {r["name"]: r for r in lock["files"]}
    for name in ("config.json", "dataset_statistics.json"):
        verify((assets / name).read_bytes(), asset_records[name])
    component_hashes = {r["name"]: verify_file(components / r["name"], r) for r in records}
    source_hashes = verify_sources(root)
    sys.dont_write_bytecode = True
    import numpy as np
    import torch
    from transformers import LlamaConfig

    torch.set_num_threads(1)
    torch.manual_seed(0)
    constants, heads, projectors = load_upstream_components(root)
    if (constants.ROBOT_PLATFORM, constants.NUM_ACTIONS_CHUNK, constants.ACTION_DIM,
        constants.PROPRIO_DIM, constants.ACTION_PROPRIO_NORMALIZATION_TYPE) != (
            "LIBERO", 8, 7, 8, constants.NormalizationType.BOUNDS_Q99):
        raise ValueError("Unexpected official platform constants")
    config = json.loads((assets / "config.json").read_text(encoding="utf-8"))
    stats = json.loads((assets / "dataset_statistics.json").read_text(encoding="utf-8"))
    dim = LlamaConfig(**config["text_config"]).hidden_size
    if dim != 4096:
        raise ValueError("Unexpected Llama dimension")
    scope = {"np": np, "NormalizationType": constants.NormalizationType,
             "ACTION_PROPRIO_NORMALIZATION_TYPE": constants.ACTION_PROPRIO_NORMALIZATION_TYPE}
    normalize = upstream_function(root / "experiments/robot/openvla_utils.py", "normalize_proprio", scope)
    unnormalize = upstream_function(root / "prismatic/extern/hf/modeling_prismatic.py",
                                    "_unnormalize_actions", scope, method=True)
    start = time.perf_counter()
    head = heads.L1RegressionActionHead(input_dim=dim, hidden_dim=dim, action_dim=7).to(torch.bfloat16).eval()
    projector = projectors.ProprioProjector(llm_dim=dim, proprio_dim=8).to(torch.bfloat16).eval()
    for model, record in zip((head, projector), records):
        state = load_state(torch, components / record["name"])
        model.load_state_dict(state, strict=True)
        del state
    with torch.inference_mode():
        zeros = torch.zeros((1, 56, dim), dtype=torch.bfloat16)
        pattern = torch.linspace(-1, 1, 56 * dim, dtype=torch.float32).reshape(1, 56, dim).to(torch.bfloat16)
        a0 = head.predict_action(zeros)
        a1 = head.predict_action(pattern)
        repeat = head.predict_action(pattern)
        p0 = projector(torch.zeros((1, 8), dtype=torch.bfloat16))
        p1 = projector(torch.linspace(-1, 1, 8, dtype=torch.float32).reshape(1, 8).to(torch.bfloat16))
        if tuple(a1.shape) != (1, 8, 7) or tuple(p1.shape) != (1, dim):
            raise ValueError("Unexpected official component output shape")
        if not all(bool(torch.isfinite(x).all()) for x in (a0, a1, repeat, p0, p1)):
            raise ValueError("Non-finite official component output")
        if not torch.equal(a1, repeat):
            raise ValueError("Non-repeatable CPU action-head output")

    class Statistics:
        def __init__(self, action):
            self.action = action

        def get_action_stats(self, key):
            return self.action

    suites = {}
    for key, row in stats.items():
        proprio = row["proprio"]
        low, high = np.array(proprio["q01"]), np.array(proprio["q99"])
        if low.shape != (8,) or high.shape != (8,):
            raise ValueError("Unexpected proprio dimension")
        sample = (low + high) / 2
        normalized = normalize(sample, proprio)
        mask = np.array(proprio.get("mask", np.ones(8, dtype=bool)), dtype=bool)
        expected = np.clip(np.where(mask, 2 * (sample - low) / (high - low + 1e-8) - 1, sample), -1, 1)
        if not np.allclose(normalized, expected) or not np.isfinite(normalized).all():
            raise ValueError("Proprio normalization mismatch")
        action = row["action"]
        test = np.tile(np.array([-1., 0., 1.])[:, None], (1, 7))
        restored = unnormalize(Statistics(action), test, key)
        amask = np.array(action.get("mask", np.ones(7, dtype=bool)), dtype=bool)
        alo, ahi = np.array(action["q01"]), np.array(action["q99"])
        expected_action = np.where(amask, 0.5 * (test + 1) * (ahi - alo + 1e-8) + alo, test)
        if not np.allclose(restored, expected_action) or not np.isfinite(restored).all():
            raise ValueError("Action unnormalization mismatch")
        suites[key] = {"proprio_dim": 8, "action_dim": 7, "action_mask": amask.tolist(),
                       "normalization_formula_verified": True}
    if len(suites) != 4:
        raise ValueError("Expected four LIBERO suites")
    result = {
        "scope": "Real official component weights and upstream modules on CPU; synthetic input only. No VLM backbone, robot action, or simulation.",
        "repository": REPOSITORY, "revision": REVISION, "upstream_commit": OFT_COMMIT,
        "source_sha256": source_hashes, "component_sha256": component_hashes,
        "versions": {k: importlib.metadata.version(k) for k in ("torch", "transformers", "diffusers", "numpy")},
        "platform": constants.ROBOT_PLATFORM, "llm_dim": dim, "dtype": "bfloat16", "device": "cpu",
        "head_parameters": sum(p.numel() for p in head.parameters()),
        "projector_parameters": sum(p.numel() for p in projector.parameters()),
        "head_input_shape": list(pattern.shape), "head_output_shape": list(a1.shape),
        "projector_output_shape": list(p1.shape), "strict_load": True, "finite": True,
        "repeat_equal": True, "head_output_sha256": tensor_hash(a1),
        "projector_output_sha256": tensor_hash(p1),
        "synthetic_head_input_change_max_output_delta": float((a1.float() - a0.float()).abs().max()),
        "synthetic_proprio_input_change_max_output_delta": float((p1.float() - p0.float()).abs().max()),
        "suite_statistics": suites, "elapsed_seconds": round(time.perf_counter() - start, 3),
        "backbone_forward": False, "closed_loop_episodes": 0,
    }
    with output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print("Official component audit passed", list(a1.shape), list(p1.shape), flush=True)


if __name__ == "__main__":
    main()
