"""Offline loader for the pinned OpenVLA-OFT LIBERO joint checkpoint.

Integrate only after the existing bridge has been inspected. The caller must
first verify the project storage budget and select one idle GPU. Set the
offline cache environment before importing Transformers or Hugging Face.
"""
from dataclasses import dataclass
import os
from pathlib import Path
import sys

from .oft_checkpoint_audit import (
    audit, parse_json, SUITES, validate_libero_constants,
)


@dataclass(frozen=True)
class Dependencies:
    torch: object
    model_factory: object
    processor_factory: object
    action_head_type: object
    proprio_type: object
    constants: object


def check_upstream_platform(argv):
    """Reject command lines that make upstream select a non-LIBERO platform."""
    command = " ".join(argv).lower()
    if "libero" not in command and ("aloha" in command or "bridge" in command):
        raise ValueError("Upstream would select non-LIBERO constants. Include the LIBERO suite in the command line")


def import_dependencies():
    import torch
    from transformers import AutoModelForVision2Seq, AutoProcessor
    from prismatic.models.action_heads import L1RegressionActionHead
    from prismatic.models.projectors import ProprioProjector
    import prismatic.vla.constants as constants
    return Dependencies(torch, AutoModelForVision2Seq, AutoProcessor,
                        L1RegressionActionHead, ProprioProjector, constants)


def check_cache_environment(checkpoint, runtime):
    checkpoint = Path(checkpoint).resolve(strict=True)
    runtime = Path(runtime).resolve(strict=True)
    if not runtime.is_dir() or runtime == checkpoint or checkpoint in runtime.parents or runtime in checkpoint.parents:
        raise ValueError("Runtime and checkpoint directories must be separate")
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        raise ValueError("Offline mode must be set before importing model libraries")
    for key in ("HF_HOME", "HF_HUB_CACHE", "HF_MODULES_CACHE",
                "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        value = os.environ.get(key)
        if not value:
            if key in ("HF_HOME", "HF_HUB_CACHE", "HF_MODULES_CACHE"):
                raise ValueError("Required cache directory is unset: " + key)
            continue
        path = Path(value)
        if not path.is_absolute():
            raise ValueError("Cache directory must be absolute: " + key)
        path = path.resolve()
        if path != runtime and runtime not in path.parents:
            raise ValueError("Cache directory escapes runtime: " + key)
    return checkpoint, runtime


def load_component(torch, component, path):
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("Invalid component state dictionary")
    normalized = {}
    for key, value in state.items():
        if not isinstance(key, str):
            raise ValueError("Invalid component state key")
        key = key[7:] if key.startswith("module.") else key
        if key in normalized:
            raise ValueError("Duplicate component state key")
        normalized[key] = value
    component.load_state_dict(normalized, strict=True)


def load_offline(checkpoint, manifest, runtime, suite, _deps=None):
    if suite not in SUITES:
        raise ValueError("Unknown LIBERO suite")
    if _deps is None:
        check_upstream_platform(sys.argv)
    checkpoint, runtime = check_cache_environment(checkpoint, runtime)
    # In production cache settings must precede all Hugging Face imports.
    if _deps is None and any(name in sys.modules for name in ("transformers", "huggingface_hub")):
        raise ValueError("Set the cache environment in a fresh process before importing model libraries")
    verification = audit(checkpoint, manifest)
    deps = _deps if _deps is not None else import_dependencies()
    validate_libero_constants(deps.constants)
    if not deps.torch.cuda.is_available() or deps.torch.cuda.device_count() != 1:
        raise ValueError("Exactly one preflighted GPU must be visible")
    if not deps.torch.cuda.is_bf16_supported():
        raise ValueError("The selected GPU must support bfloat16")
    stats = parse_json((checkpoint / "dataset_statistics.json").read_bytes())
    key = suite if suite in stats else suite + "_no_noops"
    # The upstream get_vla entry point may rewrite files in a local checkpoint.
    # Load the verified local files directly instead.
    opts = {"local_files_only": True, "trust_remote_code": True}
    processor = deps.processor_factory.from_pretrained(str(checkpoint), **opts)
    model = deps.model_factory.from_pretrained(
        str(checkpoint), torch_dtype=deps.torch.bfloat16, low_cpu_mem_usage=True, **opts)
    model.vision_backbone.set_num_images_in_input(2)
    model.norm_stats = stats
    model = model.eval().to("cuda:0")
    head = deps.action_head_type(input_dim=model.llm_dim, hidden_dim=model.llm_dim, action_dim=7)
    head = head.to(deps.torch.bfloat16).to("cuda:0").eval()
    load_component(deps.torch, head, checkpoint / "action_head--300000_checkpoint.pt")
    proprio = deps.proprio_type(llm_dim=model.llm_dim, proprio_dim=8)
    proprio = proprio.to(deps.torch.bfloat16).to("cuda:0").eval()
    load_component(deps.torch, proprio, checkpoint / "proprio_projector--300000_checkpoint.pt")
    return {"model": model, "processor": processor, "action_head": head,
            "proprio_projector": proprio, "unnorm_key": key,
            "checkpoint_audit": verification}
