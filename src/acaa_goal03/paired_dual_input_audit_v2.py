"""Replay procedural views and audit real S2 inputs at the official OFT call boundary."""
import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from acaa_goal03 import paired_view_alignment as view
from acaa_goal03.oft_component_audit import upstream_function, verify_sources, load_upstream_components
from acaa_goal03.oft_preprocess import checked_assets
from acaa_goal03.openvla_bridge import LIBERO_COMMIT, OFT_COMMIT, TokenAuditProcessor
from acaa_goal03.paired_aligned_processor import build_inputs
from acaa_goal03.paired_context_common import SEEDS, SKILLS, sha

ROOT = Path(__file__).resolve().parents[2]
BASE = "research/goal03_language/"
PLAN = BASE + "PAIRED_DUAL_INPUT_PROTOCOL_002.json"
DATA = (BASE + "PAIRED_VIEW_PROTOCOL_001.json", BASE + "PAIRED_VIEW_RESULTS_001.json",
        BASE + "runs/g03_20261219_paired_view_001.jsonl",
        BASE + "PAIRED_ALIGNED_PROCESSOR_RESULTS_001.json",
        BASE + "runs/g03_20261219_aligned_processor_001.jsonl",
        BASE + "PAIRED_ALIGNED_S2_PROTOCOL_001.json",
        BASE + "runs/g03_20261219_paired_aligned_readonly_004.jsonl",
        BASE + "openvla_model_lock.json", BASE + "PAIRED_LANGUAGE_CONTROLS.json",
        BASE + "PAIRED_DUAL_INPUT_PROTOCOL_001.json", BASE + "PAIRED_DUAL_REPLAY_RESULTS_001.json",
        BASE + "runs/g03_20261219_dual_replay_001.jsonl")
CODE = ("src/acaa_goal03/paired_dual_input_audit_v2.py", "src/acaa_goal03/paired_view_alignment.py",
        "src/acaa_goal03/paired_aligned_processor.py", "src/acaa_goal03/paired_processor_audit.py",
        "src/acaa_goal03/oft_component_audit.py", "src/acaa_goal03/openvla_bridge.py")
UPSTREAM = ("experiments/robot/openvla_utils.py", "experiments/robot/libero/libero_utils.py",
            "experiments/robot/libero/run_libero_eval.py")
FIELDS = ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos",
          "robot0_eef_quat", "robot0_gripper_qpos")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def write_new(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(value, out, indent=2, sort_keys=True)
        out.write("\n")


def protocol(root=ROOT):
    return {"schema": 1, "scope": "Development-only CPU dual-view and proprio input audit",
            "oft_commit": OFT_COMMIT, "libero_commit": LIBERO_COMMIT,
            "replays": 24, "inputs": 432, "resize": "OpenCV INTER_AREA surrogate",
            "data_sha256": {p: sha((root / p).read_bytes()) for p in DATA},
            "code_sha256_lf": {p: sha((root / p).read_text(encoding="utf-8-sig").encode()) for p in CODE},
            "limits": ["Stops before predict_action; no model forward or robot actions",
                       "OpenCV resize differs from the official TensorFlow path",
                       "Wrist mismatches are retained and exclude the pair from exact comparisons"]}


def exact_wrist_pair(x, y):
    return (x["wrist_matches_frozen"] and y["wrist_matches_frozen"]
            and x["official_wrist_sha256"] == y["official_wrist_sha256"])


def replay(a, np):
    """Capture raw observations from the existing verified procedural replay."""
    observations = []
    original = view.official_functions

    def hooked(source, numpy):
        funcs = original(source, numpy)
        primary = funcs["get_libero_image"]

        def capture(obs):
            observations.append({k: np.array(obs[k], copy=True) for k in FIELDS})
            return primary(obs)

        funcs["get_libero_image"] = capture
        return funcs

    view.official_functions = hooked
    try:
        view.execute(SimpleNamespace(upstream=a.upstream, libero=a.libero,
            candidate_dir=a.candidate_dir, config_dir=str(Path(a.work_dir) / "replay-config"),
            protocol=str(ROOT / (BASE + "PAIRED_VIEW_PROTOCOL_001.json")),
            output=a.replay_output, summary=a.replay_summary))
    finally:
        view.official_functions = original
    rows = read_rows(Path(a.replay_output))
    prior = read_rows(ROOT / (BASE + "runs/g03_20261219_paired_view_001.jsonl"))
    key = lambda r: (r["skill"], r["seed"], r["variant"])
    old = {key(r): r for r in prior}
    expected = {(s, n, v) for s in SKILLS for n in SEEDS for v in (0, 1)}
    if len(rows) != 24 or len(observations) != 24 or {key(r) for r in rows} != expected:
        raise ValueError("Incomplete replay")
    by_key = {}
    fields = ("restored_state_sha256", "stabilized_state_sha256", "official_primary_sha256",
              "official_proprio_sha256")
    for row, obs in zip(rows, observations):
        if (row["status"] != "completed" or not row["capture_reproduced"]
                or any(row[f] != old[key(row)][f] for f in fields)):
            raise ValueError("Replay differs from frozen view evidence")
        row["frozen_wrist_sha256"] = old[key(row)]["official_wrist_sha256"]
        row["wrist_matches_frozen"] = row["official_wrist_sha256"] == row["frozen_wrist_sha256"]
        by_key[key(row)] = (row, obs)
    for skill in SKILLS:
        for seed in SEEDS:
            x, y = (by_key[skill, seed, v][0] for v in (0, 1))
            if any(x[f] != y[f] for f in fields):
                raise ValueError("Paired primary or state observations differ")
            eligible = exact_wrist_pair(x, y)
            x["exact_pair"] = y["exact_pair"] = eligible
    return by_key


class StopBeforeForward(Exception):
    pass


class CaptureModel:
    def __init__(self, stats):
        self.norm_stats = stats
        self.inputs = None

    def predict_action(self, **kwargs):
        self.inputs = kwargs
        raise StopBeforeForward()


def run(a):
    work, output, summary, replay_output, replay_summary = map(Path,
        (a.work_dir, a.output, a.summary, a.replay_output, a.replay_summary))
    paths = (work, output, summary, replay_output, replay_summary)
    if os.name == "nt" and any(p.resolve().drive.upper() != "D:" for p in paths):
        raise ValueError("Outputs must be on D:")
    if len({p.resolve() for p in paths}) != len(paths) or any(p.exists() for p in paths):
        raise FileExistsError("Fresh paths required")
    if read_json(Path(a.protocol)) != protocol():
        raise ValueError("Protocol changed")
    upstream, libero, assets = map(Path, (a.upstream, a.libero, a.assets))
    source_hashes = verify_sources(upstream, UPSTREAM)
    if view.git_head(libero) != LIBERO_COMMIT:
        raise ValueError("Unpinned LIBERO")
    asset_hashes = checked_assets(assets, read_json(ROOT / (BASE + "openvla_model_lock.json")))
    work.mkdir(parents=True)
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1", HF_HOME=str(work / "hf"), HF_MODULES_CACHE=str(work / "modules"),
        TORCH_HOME=str(work / "torch"), XDG_CACHE_HOME=str(work / "xdg"),
        MPLCONFIGDIR=str(work / "mpl"), TOKENIZERS_PARALLELISM="false")
    sys.dont_write_bytecode = True
    sys.path.append(str(Path(a.sim_site).resolve()))
    import numpy as np
    import cv2
    import torch
    from PIL import Image
    from transformers import AutoProcessor

    observations = replay(a, np)
    torch.set_num_threads(1)
    constants, _, _ = load_upstream_components(upstream)
    scope = {"np": np, "torch": torch, "Image": Image, "math": math, "DEVICE": torch.device("cpu"),
             "OPENVLA_IMAGE_SIZE": 224, "NormalizationType": constants.NormalizationType,
             "ACTION_PROPRIO_NORMALIZATION_TYPE": constants.ACTION_PROPRIO_NORMALIZATION_TYPE}
    for name in ("check_image_format", "normalize_proprio", "prepare_images_for_vla", "get_vla_action"):
        upstream_function(upstream / UPSTREAM[0], name, scope)
    for name in ("get_libero_image", "get_libero_wrist_image", "quat2axisangle"):
        upstream_function(upstream / UPSTREAM[1], name, scope)
    scope["resize_image_for_policy"] = lambda img, size: cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    upstream_function(upstream / UPSTREAM[2], "prepare_observation", scope)
    stats = read_json(assets / "dataset_statistics.json")
    model = CaptureModel(stats)
    cfg = SimpleNamespace(num_images_in_input=2, use_proprio=True, center_crop=False,
                          unnorm_key="libero_spatial_no_noops")
    processor = TokenAuditProcessor(AutoProcessor.from_pretrained(str(assets), trust_remote_code=True,
                                                                 local_files_only=True))
    aligned = read_rows(ROOT / (BASE + "runs/g03_20261219_aligned_processor_001.jsonl"))
    expected = {tuple(r[k] for k in ("skill", "seed", "family", "variant", "arm")): r for r in aligned}
    counts, pixel_by_pair = defaultdict(Counter), {}
    with output.open("x", encoding="utf-8", newline="\n") as out:
        for item in build_inputs():
            key = tuple(item[k] for k in ("skill", "seed", "family", "variant", "arm"))
            if not item["text"]:
                raise ValueError("Unexpected empty text")
            replay_row, raw = observations[key[0], key[1], key[3]]
            obs = {k: v.copy() for k, v in raw.items()}
            prepared, _ = scope["prepare_observation"](obs, 224)
            model.inputs = None
            try:
                scope["get_vla_action"](cfg, model, processor, prepared, item["text"], action_head=object())
            except StopBeforeForward:
                pass
            else:
                raise ValueError("Model boundary was not intercepted")
            inputs, audits = model.inputs, processor.take()
            pixels, state = inputs["pixel_values"], np.asarray(inputs["proprio"])
            ids = inputs["input_ids"][0].tolist()
            ids_hash = sha(json.dumps(ids, separators=(",", ":")).encode())
            if (len(audits) != 2 or not all(t["matches_untruncated_text"] for t in audits)
                    or tuple(pixels.shape) != (1, 12, 224, 224) or not torch.isfinite(pixels).all()
                    or state.shape != (8,) or not np.isfinite(state).all() or np.any(np.abs(state) > 1.00001)
                    or ids_hash != expected[key]["token_ids_sha256"]):
                raise ValueError("Invalid official input boundary")
            pixel_hash = sha(pixels.contiguous().view(torch.int16).numpy().tobytes())
            state_hash = sha(state.tobytes())
            identity = (key[0], key[1], key[3])
            if pixel_by_pair.setdefault(identity, (pixel_hash, state_hash)) != (pixel_hash, state_hash):
                raise ValueError("Text or goal changed the visual/proprio input")
            counts[key[-1]]["processed"] += 1
            counts[key[-1]]["exact_pair" if replay_row["exact_pair"] else "inexact_pair"] += 1
            row = dict(zip(("skill", "seed", "family", "variant", "arm"), key))
            row.update(text_sha256=sha(item["text"].encode()), input_ids_sha256=ids_hash,
                primary_raw_sha256=replay_row["official_primary_sha256"],
                wrist_raw_sha256=replay_row["official_wrist_sha256"],
                proprio_raw_sha256=replay_row["official_proprio_sha256"],
                pixel_bfloat16_sha256=pixel_hash, normalized_proprio_sha256=state_hash,
                pixel_shape=list(pixels.shape), token_audits=audits, normalized_state=state.tolist(),
                frozen_wrist_sha256=replay_row["frozen_wrist_sha256"],
                wrist_matches_frozen=replay_row["wrist_matches_frozen"], exact_pair=replay_row["exact_pair"])
            out.write(json.dumps(row, sort_keys=True) + "\n")
    if sum(c["processed"] for c in counts.values()) != 432:
        raise ValueError("Incomplete processor matrix")
    write_new(summary, {"scope": "CPU input-boundary audit; no model forward", "counts": dict(counts),
        "protocol_sha256": sha(Path(a.protocol).read_bytes()), "output_sha256": sha(output.read_bytes()),
        "replay_sha256": sha(replay_output.read_bytes()), "upstream_sha256": source_hashes,
        "asset_sha256": asset_hashes, "unique_variant_observations": len(pixel_by_pair),
        "exact_paired_scenes": sum(observations[s, n, 0][0]["exact_pair"] for s in SKILLS for n in SEEDS),
        "resize": "OpenCV INTER_AREA surrogate", "limitations": protocol()["limits"]})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prepare")
    p.add_argument("--execute", action="store_true")
    for name in ("protocol", "upstream", "libero", "candidate-dir", "sim-site", "assets",
                 "work-dir", "output", "summary", "replay-output", "replay-summary"):
        p.add_argument("--" + name)
    a = p.parse_args()
    if a.prepare and not a.execute:
        write_new(Path(a.prepare), protocol())
    elif a.execute and not a.prepare and all(getattr(a, n) for n in
        ("protocol", "upstream", "libero", "candidate_dir", "sim_site", "assets", "work_dir",
         "output", "summary", "replay_output", "replay_summary")):
        run(a)
    else:
        p.error("Use --prepare or --execute with all paths")


if __name__ == "__main__":
    main()
