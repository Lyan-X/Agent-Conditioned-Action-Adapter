"""Exercise unmodified OFT fusion and action code with a tiny random model.

This is an integration test only. It uses no pretrained VLM weights and
provides no evidence about robot task performance.
"""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time
import types

from .oft_component_audit import load_upstream_components, upstream_function, verify_sources, SOURCE_FILES
from .oft_preprocess import checked_assets
from .openvla_bridge import TokenAuditProcessor

EXTRA_SOURCE = ("prismatic/training/train_utils.py",
                "prismatic/extern/hf/configuration_prismatic.py")


def namespace(name, directory):
    if name in sys.modules:
        raise ValueError("Unexpected preloaded package " + name)
    module = types.ModuleType(name)
    module.__path__ = [str(directory)]
    module.__package__ = name
    sys.modules[name] = module


def main():
    parser = argparse.ArgumentParser()
    for name in ("upstream", "assets", "lock", "cache", "output"):
        parser.add_argument("--" + name, required=True)
    a = parser.parse_args()
    root, assets, cache, output = (Path(getattr(a, k)).resolve()
                                   for k in ("upstream", "assets", "cache", "output"))
    if cache.exists() or output.exists():
        raise FileExistsError("Use fresh cache and output paths")
    source_hashes = verify_sources(root, SOURCE_FILES + EXTRA_SOURCE)
    lock = json.loads(Path(a.lock).read_text(encoding="utf-8"))
    asset_hashes = checked_assets(assets, lock)
    cache.mkdir(parents=True)
    os.environ.update(HF_HOME=str(cache / "hf"), HF_MODULES_CACHE=str(cache / "modules"),
                      TORCH_HOME=str(cache / "torch"), HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
    sys.dont_write_bytecode = True
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoProcessor

    torch.set_num_threads(1)
    torch.manual_seed(314159)
    start = time.perf_counter()
    constants, heads, projectors = load_upstream_components(root)
    for name, relative in (("prismatic.training", "prismatic/training"),
                           ("prismatic.extern", "prismatic/extern"),
                           ("prismatic.extern.hf", "prismatic/extern/hf")):
        namespace(name, root / relative)
    model_code = importlib.import_module("prismatic.extern.hf.modeling_prismatic")
    config_code = importlib.import_module("prismatic.extern.hf.configuration_prismatic")
    config = json.loads((assets / "config.json").read_text(encoding="utf-8"))
    stats = json.loads((assets / "dataset_statistics.json").read_text(encoding="utf-8"))
    tiny_text = {"model_type": "llama", "hidden_size": 64, "intermediate_size": 128,
                 "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 4,
                 "vocab_size": 32064, "max_position_embeddings": 2048, "pad_token_id": 32000}
    cfg_model = config_code.OpenVLAConfig(vision_backbone_id=config["vision_backbone_id"],
                                        llm_backbone_id=config["llm_backbone_id"],
                                        arch_specifier=config["arch_specifier"],
                                        use_fused_vision_backbone=True, text_config=tiny_text)
    # Small random TIMM backbones avoid downloading any pretrained weights.
    cfg_model.timm_model_ids = ["vit_tiny_patch16_224", "vit_tiny_patch16_224"]
    cfg_model.timm_override_act_layers = [None, None]
    cfg_model.image_sizes = [224, 224]
    cfg_model._attn_implementation = "eager"
    model = model_code.OpenVLAForActionPrediction(cfg_model).to(torch.bfloat16).eval()
    model.norm_stats = stats
    model.vision_backbone.set_num_images_in_input(2)
    head = heads.L1RegressionActionHead(input_dim=64, hidden_dim=64, action_dim=7).to(torch.bfloat16).eval()
    projector = projectors.ProprioProjector(llm_dim=64, proprio_dim=8).to(torch.bfloat16).eval()
    processor = AutoProcessor.from_pretrained(str(assets), trust_remote_code=True, local_files_only=True)
    wrapped = TokenAuditProcessor(processor)

    # Execute the exact verified upstream preprocessing and action-call functions.
    # The images already have size 224 and crop is explicitly disabled in this test.
    scope = {"np": np, "torch": torch, "Image": Image, "DEVICE": torch.device("cpu"),
             "OPENVLA_IMAGE_SIZE": 224, "NormalizationType": constants.NormalizationType,
             "ACTION_PROPRIO_NORMALIZATION_TYPE": constants.ACTION_PROPRIO_NORMALIZATION_TYPE}
    utils = root / "experiments/robot/openvla_utils.py"
    for name in ("check_image_format", "normalize_proprio", "prepare_images_for_vla", "get_vla_action"):
        upstream_function(utils, name, scope)
    run = scope["get_vla_action"]
    cfg = types.SimpleNamespace(num_images_in_input=2, use_proprio=True, center_crop=False,
                                unnorm_key="libero_spatial_no_noops")
    y, x = np.indices((224, 224))
    image = np.stack((x % 256, y % 256, (x + y) % 256), axis=-1).astype(np.uint8)
    wrist = np.ascontiguousarray(image[::-1, ::-1])
    proprio = (np.array(stats[cfg.unnorm_key]["proprio"]["q01"]) +
               np.array(stats[cfg.unnorm_key]["proprio"]["q99"])) / 2

    def query(label, proc, full=image, state=proprio):
        obs = {"full_image": full.copy(), "wrist_image": wrist.copy(), "state": state.copy()}
        return np.asarray(run(cfg, model, proc, obs, label, action_head=head,
                              proprio_projector=projector), dtype=np.float64)

    raw = query("put the red cup on the left plate", processor)
    pair = query("put the red cup on the left plate", wrapped)
    token_audit = wrapped.take()
    changed_text = query("put the blue cup on the right plate", wrapped)
    wrapped.take()
    changed_image = query("put the red cup on the left plate", wrapped, full=wrist)
    wrapped.take()
    changed_state = query("put the red cup on the left plate", wrapped, state=proprio + 0.01)
    wrapped.take()
    if raw.shape != (8, 7) or not all(np.isfinite(a).all() for a in
                                      (raw, pair, changed_text, changed_image, changed_state)):
        raise ValueError("Invalid action output")
    if not np.array_equal(raw, pair) or len(token_audit) != 2 or not all(
            r["matches_untruncated_text"] for r in token_audit):
        raise ValueError("Wrapper or two-view token parity failed")
    result = {
        "scope": "Tiny random, untrained OFT integration test only. Synthetic images and state. No pretrained VLM, crop, simulator, or closed-loop results.",
        "source_sha256": source_hashes, "asset_sha256": asset_hashes,
        "seed": 314159, "device": "cpu", "dtype": "bfloat16",
        "tiny_llm_hidden_dim": 64, "tiny_llm_layers": 2,
        "vision_backbones": ["vit_tiny_patch16_224", "vit_tiny_patch16_224"],
        "views": 2, "patches_per_view": model.vision_backbone.get_num_patches(),
        "action_shape": list(raw.shape), "raw_wrapper_equal": True,
        "tokens_per_view": [r["actual_tokens"] for r in token_audit],
        "finite": True, "action_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
        "synthetic_max_action_delta": {"text": float(np.abs(raw - changed_text).max()),
            "primary_image": float(np.abs(raw - changed_image).max()),
            "proprio": float(np.abs(raw - changed_state).max())},
        "backbone_pretrained": False, "closed_loop_episodes": 0,
        "elapsed_seconds": round(time.perf_counter() - start, 3),
    }
    with output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print("Synthetic upstream integration passed", raw.shape, flush=True)


if __name__ == "__main__":
    main()
