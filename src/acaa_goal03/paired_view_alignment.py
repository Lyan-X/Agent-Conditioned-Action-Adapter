"""Audit paired camera orientation using restored procedural states and pinned OFT code."""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from acaa_goal03.openvla_bridge import LIBERO_COMMIT, OFT_COMMIT, git_head
from acaa_goal03.paired_context_common import SEEDS, SKILLS, sha

ROOT = Path(__file__).resolve().parents[2]
BASE = "research/goal03_language/"
CAPTURE = BASE + "figures/paired_context_capture_001"
CODE = ("src/acaa_goal03/paired_view_alignment.py", "src/acaa_goal03/paired_context_common.py",
        "src/acaa_goal03/paired_context_capture.py", "src/acaa_goal03/physics_cross_skill_v4.py")
OFFICIAL = "experiments/robot/libero/libero_utils.py"
FUNCTIONS = ("get_libero_image", "get_libero_wrist_image", "quat2axisangle")


def official_source(upstream):
    if git_head(upstream) != OFT_COMMIT:
        raise ValueError("Unpinned OpenVLA source")
    return subprocess.check_output(["git", "-C", str(upstream), "show", OFT_COMMIT + ":" + OFFICIAL])


def official_functions(source, np):
    tree = ast.parse(source.decode("utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in FUNCTIONS]
    if {n.name for n in nodes} != set(FUNCTIONS):
        raise ValueError("Official image functions missing")
    namespace = {"np": np, "math": math}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), OFFICIAL, "exec"), namespace)
    return namespace


def protocol(upstream, root=ROOT):
    source = official_source(upstream)
    return {
        "schema": 1, "oft_commit": OFT_COMMIT, "libero_commit": LIBERO_COMMIT,
        "official_source_sha256": sha(source),
        "code_sha256_lf": {p: sha((root / p).read_text(encoding="utf-8-sig").encode()) for p in CODE},
        "data_sha256": {p: sha((root / p).read_bytes()) for p in
                        (CAPTURE + "/capture.jsonl", BASE + "candidate_registry.json",
                         BASE + "PAIRED_CONTEXT_PROTOCOL.json")},
        "skills": list(SKILLS), "seeds": list(SEEDS), "variants": [0, 1],
        "scope": "Existing procedural development states, dual raw views and official image orientation",
        "checks": ["Restore recorded state and ten stabilization steps",
                   "Compare saved S2 primary image with raw and official OFT primary orientation",
                   "Compare official wrist and proprioception across paired variants"],
        "limits": ["No official initial states, model forward, or learned rollout",
                   "No TensorFlow resize, crop, or pixel-level model equivalence"],
    }


def summarize(rows):
    completed = [r for r in rows if r["status"] == "completed"]
    pairs = defaultdict(list)
    for r in completed:
        pairs[r["skill"], r["seed"]].append(r)
    fields = ("stabilized_state_sha256", "official_primary_sha256", "official_wrist_sha256",
              "official_proprio_sha256")
    equal_pairs = sum(len(p) == 2 and {r["variant"] for r in p} == {0, 1} and
                      all(p[0][k] == p[1][k] for k in fields) for p in pairs.values())
    return {
        "attempts": len(rows), "completed": len(completed), "errors": len(rows) - len(completed),
        "capture_reproduced": sum(r["capture_reproduced"] for r in completed),
        "official_primary_equals_saved": sum(r["official_primary_equals_saved"] for r in completed),
        "official_primary_equals_horizontal_flip_of_saved": sum(
            r["official_primary_equals_horizontal_flip_of_saved"] for r in completed),
        "official_wrist_is_180_rotation": sum(r["official_wrist_is_180_rotation"] for r in completed),
        "paired_dual_view_and_proprio_equal": equal_pairs, "planned_pairs": len(SKILLS) * len(SEEDS),
        "status_counts": dict(Counter(r["status"] for r in rows)),
    }


def execute(args):
    upstream, source, candidate, config, output, summary = map(
        lambda p: Path(p).resolve(), (args.upstream, args.libero, args.candidate_dir,
                                      args.config_dir, args.output, args.summary))
    if os.name == "nt" and any(p.drive.upper() != "D:" for p in (config, output, summary)):
        raise ValueError("Windows outputs must be on D:")
    if len({config, output, summary}) != 3 or any(p.exists() for p in (config, output, summary)):
        raise FileExistsError("Fresh output and configuration paths required")
    locked = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    if locked != protocol(upstream) or git_head(source) != LIBERO_COMMIT:
        raise ValueError("Protocol or source changed")
    base = source / "libero" / "libero"
    config.mkdir(parents=True)
    with (config / "config.yaml").open("x", encoding="utf-8") as out:
        json.dump({"benchmark_root": str(base), "bddl_files": str(base / "bddl_files"),
                   "init_states": str(base / "init_files"), "assets": str(base / "assets"),
                   "datasets": str(config / "unused_datasets")}, out)
    os.environ.update(LIBERO_CONFIG_PATH=str(config), CUDA_VISIBLE_DEVICES="", MUJOCO_GL="glfw",
                      PYTHONDONTWRITEBYTECODE="1", XDG_CACHE_HOME=str(config / "xdg"),
                      MPLCONFIGDIR=str(config / "matplotlib"), NUMBA_CACHE_DIR=str(config / "numba"))
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source))
    import numpy as np
    from PIL import Image
    from libero.libero.envs import OffScreenRenderEnv
    from acaa_goal03.physics_cross_skill_v4 import derived_pairs

    functions = official_functions(official_source(upstream), np)
    capture = ROOT / CAPTURE
    caprows = [json.loads(s) for s in (capture / "capture.jsonl").read_text(encoding="utf-8").splitlines()]
    records = {(r["skill"], r["seed"]): r for r in caprows[1:]}
    if len(records) != len(caprows) - 1 or set(records) != {(s, n) for s in SKILLS for n in SEEDS}:
        raise ValueError("Capture membership changed")
    registry = json.loads((ROOT / BASE / "candidate_registry.json").read_text(encoding="utf-8-sig"))
    paths = derived_pairs(source, config, registry, candidate)
    rows = []
    with output.open("x", encoding="utf-8", newline="\n") as out:
        for skill in SKILLS:
            bddl, _ = paths[skill]
            for seed in SEEDS:
                record = records[skill, seed]
                for variant in (0, 1):
                    start, env = time.perf_counter(), None
                    row = {"skill": skill, "seed": seed, "variant": variant}
                    try:
                        if not record["pair_valid"] or record["state_file"] != f"{skill}_{seed}.npy":
                            raise ValueError("Invalid capture")
                        if sha(bddl[variant].read_text(encoding="utf-8").encode()) != record["bddl_sha256_lf"][variant]:
                            raise ValueError("BDDL mismatch")
                        state = np.load(capture / record["state_file"], allow_pickle=False)
                        if sha(state.tobytes()) != record["state_sha256"]:
                            raise ValueError("State mismatch")
                        v = record["variants"][variant]
                        name = f"{skill}_{seed}_v{variant}.png"
                        if v["image_file"] != name or sha((capture / name).read_bytes()) != v["image_sha256"]:
                            raise ValueError("Image mismatch")
                        with Image.open(capture / name) as im:
                            saved = np.asarray(im.convert("RGB")).copy()
                        np.random.seed(seed)
                        env = OffScreenRenderEnv(bddl_file_name=str(bddl[variant]),
                            camera_names=["agentview", "robot0_eye_in_hand"],
                            camera_heights=256, camera_widths=256)
                        env.seed(seed)
                        env.reset()
                        env.seed(0)
                        env.reset()
                        env.set_init_state(state)
                        restored = sha(env.get_sim_state().tobytes())
                        for _ in range(10):
                            obs, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                            if done:
                                raise ValueError("Stabilization terminated")
                        stable = sha(env.get_sim_state().tobytes())
                        primary = np.ascontiguousarray(functions["get_libero_image"](obs))
                        wrist = np.ascontiguousarray(functions["get_libero_wrist_image"](obs))
                        if primary.shape != (256, 256, 3) or wrist.shape != (256, 256, 3):
                            raise ValueError("Unexpected camera shape")
                        raw_proprio = b"".join(np.asarray(obs[k]).tobytes() for k in
                            ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"))
                        proprio = np.concatenate((obs["robot0_eef_pos"],
                            functions["quat2axisangle"](obs["robot0_eef_quat"].copy()),
                            obs["robot0_gripper_qpos"]))
                        if proprio.shape != (8,) or not np.isfinite(proprio).all():
                            raise ValueError("Invalid proprioception")
                        vertical = np.ascontiguousarray(obs["agentview_image"][::-1])
                        row.update(status="completed",
                            restored_state_sha256=restored, stabilized_state_sha256=stable,
                            official_primary_sha256=sha(primary.tobytes()),
                            official_wrist_sha256=sha(wrist.tobytes()),
                            official_proprio_sha256=sha(proprio.tobytes()),
                            saved_primary_sha256=sha(saved.tobytes()),
                            capture_reproduced=(restored == record["state_sha256"] and
                                stable == v["stabilized_state_sha256"] and
                                sha(vertical.tobytes()) == v["rgb_sha256"] and
                                sha(raw_proprio) == v["proprio_sha256"] and np.array_equal(saved, vertical)),
                            official_primary_equals_saved=bool(np.array_equal(primary, saved)),
                            official_primary_equals_horizontal_flip_of_saved=bool(np.array_equal(primary, saved[:, ::-1])),
                            official_wrist_is_180_rotation=bool(np.array_equal(
                                wrist, obs["robot0_eye_in_hand_image"][::-1, ::-1])))
                    except Exception as exc:
                        row.update(status="error", error_type=type(exc).__name__)
                    finally:
                        if env is not None:
                            env.close()
                    row["seconds"] = time.perf_counter() - start
                    rows.append(row)
                    out.write(json.dumps(row, sort_keys=True) + "\n")
                    out.flush()
    result = {"scope": locked["scope"], "protocol_sha256": sha(Path(args.protocol).read_bytes()),
              "run_sha256": sha(output.read_bytes()), "counts": summarize(rows),
              "limitations": locked["limits"]}
    with summary.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(result, out, indent=2, sort_keys=True)
        out.write("\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prepare")
    p.add_argument("--execute", action="store_true")
    for name in ("upstream", "libero", "candidate-dir", "config-dir", "protocol", "output", "summary"):
        p.add_argument("--" + name)
    a = p.parse_args()
    if a.prepare and a.upstream and not a.execute:
        with Path(a.prepare).open("x", encoding="utf-8", newline="\n") as out:
            json.dump(protocol(a.upstream), out, indent=2, sort_keys=True)
            out.write("\n")
    elif a.execute and not a.prepare and all(getattr(a, n) for n in
            ("upstream", "libero", "candidate_dir", "config_dir", "protocol", "output", "summary")):
        execute(a)
    else:
        p.error("Use --prepare with --upstream or --execute with all paths")


if __name__ == "__main__":
    main()
