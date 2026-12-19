"""CPU integration smoke test using an untrained miniature OFT in procedural LIBERO.

This checks the data path only. It cannot estimate the joint checkpoint's success.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import types
from collections import deque
import math

from .benchmark import baseline_text
from .libero_cases import make_case
from .oft_component_audit import SOURCE_FILES, load_upstream_components, upstream_function, verify_sources
from .oft_loop_integration import FILES as LOOP_FILES
from .oft_preprocess import checked_assets, official_template
from .oft_synthetic_integration import EXTRA_SOURCE, namespace
from .openvla_bridge import LIBERO_COMMIT, TokenAuditProcessor, compare_traces, git_head
from .paired_sim import run_exclusive
from .telemetry import ContextTraceEnv


def main():
    p = argparse.ArgumentParser()
    for name in ("upstream", "libero", "sim-site", "assets", "lock", "registry",
                 "protocol", "work-dir", "output"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    upstream, libero, sim_site, assets, work, output = (
        Path(x).resolve() for x in (a.upstream, a.libero, a.sim_site, a.assets, a.work_dir, a.output))
    if work.exists() or output.exists():
        raise FileExistsError("Use fresh work and output paths")
    protocol_bytes = Path(a.protocol).read_bytes()
    protocol = json.loads(protocol_bytes)
    if protocol != {"scope": "procedural_cpu_integration_only", "task_id": 3,
                    "seed": 3300501, "model_seed": 314159, "wait_steps": 10,
                    "control_steps": 8, "arms": ["F", "T"], "variant": 0,
                    "dtype": "bfloat16", "pretrained_vlm": False}:
        raise ValueError("Unexpected integration protocol")
    if git_head(libero) != LIBERO_COMMIT:
        raise ValueError("Unpinned LIBERO source")
    source_hashes = verify_sources(upstream, tuple(dict.fromkeys(SOURCE_FILES + LOOP_FILES + EXTRA_SOURCE)))
    official_template(upstream)
    lock = json.loads(Path(a.lock).read_text(encoding="utf-8-sig"))
    asset_hashes = checked_assets(assets, lock)
    registry = json.loads(Path(a.registry).read_text(encoding="utf-8-sig"))
    entry = registry["tasks"][str(protocol["task_id"])]
    if registry["libero_commit"] != LIBERO_COMMIT:
        raise ValueError("Unpinned candidate registry")
    bddl = libero / "libero/libero/bddl_files/libero_spatial" / (entry["source_name"] + ".bddl")
    if hashlib.sha256(bddl.read_text(encoding="utf-8").encode()).hexdigest() != entry["source_sha256_lf"]:
        raise ValueError("Changed source BDDL")
    predicates = [v["predicate"] for v in entry["variants"]]
    case = make_case(protocol["task_id"], 0, "C1", protocol["variant"])
    if case.expected_target != entry["variants"][protocol["variant"]]["description"]:
        raise ValueError("Candidate mapping mismatch")
    texts = [baseline_text(case, arm) for arm in protocol["arms"]]
    if texts[0] != texts[1]:
        raise ValueError("F and T must have equivalent text in this fixture")

    work.mkdir(parents=True)
    config_dir = work / "libero"
    config_dir.mkdir()
    base = libero / "libero/libero"
    (config_dir / "config.yaml").write_text(json.dumps({
        "benchmark_root": str(base), "bddl_files": str(base / "bddl_files"),
        "init_states": str(base / "init_files"), "assets": str(base / "assets"),
        "datasets": str(work / "unused_datasets")}), encoding="utf-8")
    os.environ.update(LIBERO_CONFIG_PATH=str(config_dir), MUJOCO_GL="glfw",
                      CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HOME=str(work / "hf"), HF_MODULES_CACHE=str(work / "modules"),
                      TORCH_HOME=str(work / "torch"), MPLCONFIGDIR=str(work / "mpl"),
                      XDG_CACHE_HOME=str(work / "xdg"), TOKENIZERS_PARALLELISM="false")
    sys.dont_write_bytecode = True
    sys.path.append(str(sim_site))
    sys.path.insert(0, str(libero))

    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from libero.libero.envs import OffScreenRenderEnv
    import importlib

    torch.set_num_threads(1)
    torch.manual_seed(protocol["model_seed"])
    constants, heads, projectors = load_upstream_components(upstream)
    if (constants.ROBOT_PLATFORM, constants.NUM_ACTIONS_CHUNK, constants.ACTION_DIM,
            constants.PROPRIO_DIM) != ("LIBERO", 8, 7, 8):
        raise ValueError("Incorrect platform constants")
    for name, relative in (("prismatic.training", "prismatic/training"),
                           ("prismatic.extern", "prismatic/extern"),
                           ("prismatic.extern.hf", "prismatic/extern/hf")):
        namespace(name, upstream / relative)
    model_code = importlib.import_module("prismatic.extern.hf.modeling_prismatic")
    config_code = importlib.import_module("prismatic.extern.hf.configuration_prismatic")
    config = json.loads((assets / "config.json").read_text(encoding="utf-8"))
    stats = json.loads((assets / "dataset_statistics.json").read_text(encoding="utf-8"))
    tiny_text = {"model_type": "llama", "hidden_size": 64, "intermediate_size": 128,
                 "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 4,
                 "vocab_size": 32064, "max_position_embeddings": 2048, "pad_token_id": 32000}
    model_cfg = config_code.OpenVLAConfig(vision_backbone_id=config["vision_backbone_id"],
        llm_backbone_id=config["llm_backbone_id"], arch_specifier=config["arch_specifier"],
        use_fused_vision_backbone=True, text_config=tiny_text)
    model_cfg.timm_model_ids = ["vit_tiny_patch16_224", "vit_tiny_patch16_224"]
    model_cfg.timm_override_act_layers = [None, None]
    model_cfg.image_sizes = [224, 224]
    model_cfg._attn_implementation = "eager"
    model = model_code.OpenVLAForActionPrediction(model_cfg).to(torch.bfloat16).eval()
    model.norm_stats = stats
    model.vision_backbone.set_num_images_in_input(2)
    head = heads.L1RegressionActionHead(input_dim=64, hidden_dim=64, action_dim=7).to(torch.bfloat16).eval()
    projector = projectors.ProprioProjector(llm_dim=64, proprio_dim=8).to(torch.bfloat16).eval()
    processor = TokenAuditProcessor(AutoProcessor.from_pretrained(str(assets), trust_remote_code=True,
                                                                 local_files_only=True))
    cfg = types.SimpleNamespace(model_family="openvla", num_steps_wait=protocol["wait_steps"],
        num_open_loop_steps=8, num_images_in_input=2, use_proprio=True, center_crop=False,
        unnorm_key="libero_spatial_no_noops")
    scope = {"np": np, "torch": torch, "Image": Image, "math": math, "deque": deque,
             "DEVICE": torch.device("cpu"), "OPENVLA_IMAGE_SIZE": 224,
             "NormalizationType": constants.NormalizationType,
             "ACTION_PROPRIO_NORMALIZATION_TYPE": constants.ACTION_PROPRIO_NORMALIZATION_TYPE}
    action_utils = upstream / "experiments/robot/openvla_utils.py"
    robot_utils = upstream / "experiments/robot/robot_utils.py"
    libero_utils = upstream / "experiments/robot/libero/libero_utils.py"
    evaluator = upstream / "experiments/robot/libero/run_libero_eval.py"
    for name in ("check_image_format", "normalize_proprio", "prepare_images_for_vla", "get_vla_action"):
        upstream_function(action_utils, name, scope)
    for name in ("normalize_gripper_action", "invert_gripper_action"):
        upstream_function(robot_utils, name, scope)
    for name in ("get_libero_dummy_action", "get_libero_image", "get_libero_wrist_image", "quat2axisangle"):
        upstream_function(libero_utils, name, scope)
    # The isolated Windows environment has no TensorFlow. This is an explicitly
    # recorded resize surrogate, and is never used in the native evaluation.
    scope["resize_image_for_policy"] = lambda img, size: cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    for name in ("prepare_observation", "process_action"):
        upstream_function(evaluator, name, scope)
    def prepare(obs):
        return scope["prepare_observation"](obs, 224)
    def infer(obs, text):
        actions = scope["get_vla_action"](cfg, model, processor, obs, text,
                                         action_head=head, proprio_projector=projector)
        records = processor.take()
        if len(records) != 2 or not all(r["matches_untruncated_text"] for r in records):
            raise ValueError("Dual-view processor audit failed")
        calls.append(records)
        return actions

    np.random.seed(protocol["seed"])
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
    episodes = []
    start = time.perf_counter()
    try:
        env.seed(protocol["seed"])
        env.reset()
        state = env.get_sim_state().copy()
        state_hash = hashlib.sha256(state.tobytes()).hexdigest()
        for arm, text in zip(protocol["arms"], texts):
            np.random.seed(protocol["seed"])
            calls = []
            traced = ContextTraceEnv(env, [p[1] for p in predicates], predicates[0][2])
            result = run_exclusive(cfg, traced, state, text, predicates[0], predicates[1],
                prepare, infer, scope["process_action"], scope["get_libero_dummy_action"],
                protocol["control_steps"], evaluate=env.env._eval_predicate)
            episodes.append({"arm": arm, "text": text, "result": result,
                             "processor_calls": calls, "trace": traced.trace})
    finally:
        env.close()
    left, right = episodes
    parity = {"first_observation": left["result"]["first_observation_sha256"] ==
                                   right["result"]["first_observation_sha256"],
              "first_block": left["result"]["first_block"] == right["result"]["first_block"],
              "trace": compare_traces(left["trace"], right["trace"]) is None}
    result = {"scope": protocol["scope"], "status": "pass" if all(parity.values()) else "fail",
              "limitations": ["Random miniature model and heads", "Procedural initial state",
                              "OpenCV resize surrogate", "No real S2 generation or official policy evaluation"],
              "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
              "source_sha256": source_hashes, "asset_sha256": asset_hashes,
              "initial_state_sha256": state_hash, "parity": parity, "episodes": episodes,
              "seconds": time.perf_counter() - start}
    with output.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(result, out, indent=2, sort_keys=True)
        out.write("\n")
    print("CPU context integration:", result["status"], parity, flush=True)
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
