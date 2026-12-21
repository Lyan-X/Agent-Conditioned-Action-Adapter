"""Run language interfaces on previously exposed paired procedural scenes.

The native OpenVLA policy and official action conversion remain unchanged.
"""
import argparse
import csv
import gzip
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from acaa_goal03 import openvla_bridge as bridge
from acaa_goal03 import openvla_bridge_guarded as guard
from acaa_goal03 import nvidia_egl
from acaa_goal03 import oft_readonly_loader as loader
from acaa_goal03 import verified_openvla_readonly as verified
from acaa_goal03.paired_context_common import SEEDS, SKILLS, FAMILIES, context_fixture, sha
from acaa_goal03.paired_sim import run_exclusive

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "research/goal03_language"
CAPTURE = BASE / "figures/paired_context_capture_001"
PROTOCOL = BASE / "PAIRED_LANGUAGE_ROLLOUT_PROTOCOL_004.json"
PROJECTED = 512 * 1024**2


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line]


def event(name, **fields):
    print(json.dumps(dict(event=name, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                          **fields), sort_keys=True), flush=True)


def verify_inputs():
    protocol = read_json(PROTOCOL)
    if protocol["seeds"] != list(SEEDS) or protocol["skills"] != list(SKILLS):
        raise ValueError("Protocol membership changed")
    previous = BASE / protocol["previous_protocol"]
    if previous.parent != BASE or sha(previous.read_bytes()) != protocol["previous_protocol_sha256"]:
        raise ValueError("Previous protocol integrity mismatch")
    for name, expected in protocol["input_sha256"].items():
        path = (ROOT / name).resolve()
        if ROOT not in path.parents or sha(path.read_bytes()) != expected:
            raise ValueError("Input integrity mismatch")
    return protocol


def select_gpu(reserved):
    rows = csv.reader(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,pci.bus_id,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True).splitlines())
    with nvidia_egl.nvidia_mapping(bridge):
        mapping = nvidia_egl.isolated_mapping()
        for row in rows:
            index, name, pci, used, util = map(str.strip, row)
            if "RTX 4090" not in name or int(used) > 256 or int(util) > 5:
                continue
            for egl, address in mapping.items():
                if address == bridge.canonical_pci(pci):
                    try:
                        return bridge.preflight_gpu(int(index), int(egl), reserved)
                    except RuntimeError:
                        pass
    raise RuntimeError("No eligible idle RTX 4090 with verified EGL mapping")


def rebuild_candidates(libero, directory, registry):
    from acaa_goal03.libero_cases import CANDIDATES, build_variants
    directory.mkdir()
    entry = registry["tasks"]["3"]
    path = libero / "libero/libero/bddl_files/libero_spatial" / (entry["source_name"] + ".bddl")
    text = path.read_text(encoding="utf-8")
    if sha(text.encode()) != entry["source_sha256_lf"]:
        raise ValueError("Candidate source mismatch")
    for i, variant in enumerate(build_variants(text, CANDIDATES[3])):
        item = entry["variants"][i]
        if sha(variant["bddl"].encode()) != item["sha256_lf"]:
            raise ValueError("Candidate definition mismatch")
        with (directory / item["file"]).open("x", encoding="utf-8", newline="\n") as out:
            out.write(variant["bddl"])


def key(row):
    return row["skill"], row["seed"], row["family"], row["variant"]


class SampleTrace:
    def __init__(self, inner):
        self.inner = inner
        self.samples = []
        self.steps = 0

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def set_init_state(self, state):
        expected = sha(state.tobytes())
        obs = self.inner.set_init_state(state)
        if sha(self.inner.get_sim_state().tobytes()) != expected:
            raise ValueError("Restored initial state mismatch")
        return obs

    def step(self, action):
        result = self.inner.step(action)
        obs, _, done, _ = result
        if self.steps % 8 == 0 or done:
            self.samples.append({"step": self.steps, "action": [float(x) for x in action],
                "eef": [float(x) for x in obs["robot0_eef_pos"]], "done": bool(done)})
        self.steps += 1
        return result


def execute(args):
    own, peer, personal = (Path(p).resolve(strict=True) for p in
                            (args.project_root, args.peer_root, args.personal_root))
    os.environ["ACAA_PERSONAL_ROOT"] = str(personal)
    storage = guard.check_storage(own, peer, args.reserved_bytes, PROJECTED)
    run = Path(args.run_dir).resolve()
    if own not in run.parents or run.exists():
        raise ValueError("Fresh project run directory required")
    protocol = verify_inputs()
    work = Path(args.deployment).resolve(strict=True)
    if work.parent != own:
        raise ValueError("Invalid deployment")
    upstream, transformer, libero = (work / "sources" / x for x in
                                      ("openvla-oft", "transformers", "libero"))
    for path, commit in ((upstream, bridge.OFT_COMMIT), (transformer, bridge.TRANSFORMERS_COMMIT),
                         (libero, bridge.LIBERO_COMMIT)):
        if bridge.git_head(path) != commit:
            raise ValueError("Unpinned upstream")
    gpu = select_gpu(args.reserved_uuid)
    run.mkdir(parents=True, exist_ok=False)
    runtime_root = run / "loader"
    runtime_root.mkdir()
    runtime = runtime_root / "_runtime"
    runtime.mkdir()
    cfg_dir = runtime / "libero"
    cfg_dir.mkdir()
    for name in ("tmp", "home"):
        (runtime / name).mkdir()
    base = libero / "libero/libero"
    with (cfg_dir / "config.yaml").open("x", encoding="utf-8") as out:
        json.dump({"benchmark_root": str(base), "bddl_files": str(base / "bddl_files"),
                   "init_states": str(base / "init_files"), "assets": str(base / "assets"),
                   "datasets": str(runtime / "datasets")}, out)
    os.environ.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
        "LIBERO_CONFIG_PATH": str(cfg_dir), "HOME": str(runtime / "home"),
        "TMPDIR": str(runtime / "tmp"), "TMP": str(runtime / "tmp"), "TEMP": str(runtime / "tmp"),
        "XDG_CACHE_HOME": str(runtime / "xdg"), "MPLCONFIGDIR": str(runtime / "matplotlib"),
        "TORCH_HOME": str(runtime / "torch"), "NUMBA_CACHE_DIR": str(runtime / "numba"),
        "CUDA_CACHE_DISABLE": "1", "TOKENIZERS_PARALLELISM": "false", "WANDB_MODE": "disabled",
        "OPENBLAS_NUM_THREADS": "1"})
    sys.dont_write_bytecode = True
    sys.argv = ["libero_goal03"]
    os.chdir(upstream)
    sys.path[:0] = [str(transformer / "src"), str(upstream), str(libero)]
    public_gpu = {k: v for k, v in gpu.items() if k != "uuid"}
    event("preflight", gpu=public_gpu, storage=storage, protocol_sha256=sha(PROTOCOL.read_bytes()))
    with verified.isolated_cache(runtime_root):
        import tensorflow as tf
        tf.config.set_visible_devices([], "GPU")
        module = importlib.import_module("experiments.robot.libero.run_libero_eval")
        utils = importlib.import_module("experiments.robot.libero.libero_utils")
        robot = importlib.import_module("experiments.robot.robot_utils")
        from libero.libero.envs import OffScreenRenderEnv
        import numpy as np
        from PIL import Image
        cfg = module.GenerateConfig(pretrained_checkpoint=str(work / "checkpoint"),
                                    task_suite_name="libero_goal")
        module.validate_config(cfg)
        if cfg.num_steps_wait != 10 or cfg.num_open_loop_steps != 8:
            raise ValueError("Unexpected stabilization or action chunk")
        robot.set_seed_everywhere(cfg.seed)
        checkpoint = work / "checkpoint"
        manifest = verified.manifest_from_lock(checkpoint, BASE / "openvla_model_lock.json")
        start = time.perf_counter()
        deps = loader.import_dependencies()
        loaded = loader.load_offline(checkpoint, manifest, runtime, cfg.task_suite_name, _deps=deps)
        module.check_unnorm_key(cfg, loaded["model"])
        if cfg.unnorm_key != loaded["unnorm_key"]:
            raise ValueError("Normalization key mismatch")
        event("model_loaded", seconds=time.perf_counter()-start, unnorm_key=cfg.unnorm_key,
              revision=manifest["revision"])
        resize = robot.get_image_resize_size(cfg)
        model, head, proprio, processor = (loaded[k] for k in
                                           ("model", "action_head", "proprio_projector", "processor"))
        def infer(obs, text):
            return robot.get_action(cfg, model, obs, text, processor=processor, action_head=head,
                proprio_projector=proprio, noisy_action_projector=None, use_film=cfg.use_film)
        registry = read_json(BASE / "candidate_registry.json")
        candidate = run / "candidates"
        rebuild_candidates(libero, candidate, registry)
        bddl = run / "bddl"
        bddl.mkdir()
        from acaa_goal03.physics_cross_skill_v4 import derived_pairs
        pairs = derived_pairs(libero, bddl, registry, candidate)
        captures = {(r["skill"], r["seed"]): r for r in read_lines(CAPTURE / "capture.jsonl")[1:]}
        views = {(r["skill"], r["seed"], r["variant"]): r for r in
                 read_lines(BASE / "runs/g03_20261219_paired_view_001.jsonl")}
        frames = {(r["skill"], r["seed"]): r for r in
                  read_json(BASE / "PAIRED_ALIGNED_S2_PROTOCOL_001.json")["frames"]}
        controls = {key(r): r for r in read_json(BASE / "PAIRED_LANGUAGE_CONTROLS.json")["records"]}
        generations = {(*key(r), r["arm"]): r for r in read_lines(
            BASE / "runs/g03_20261219_paired_aligned_readonly_004.jsonl")[1:]}
        expected = {(s, n, f, v) for s in SKILLS for n in SEEDS for f in FAMILIES for v in (0, 1)}
        if set(controls) != expected or set(generations) != {(*k, a) for k in expected for a in ("G", "G+")}:
            raise ValueError("Incomplete language input")
        states = {}
        for s in SKILLS:
            paths, _ = pairs[s]
            for n in SEEDS:
                cap = captures[s, n]
                state = np.load(CAPTURE / cap["state_file"], allow_pickle=False)
                if not cap["pair_valid"] or sha(state.tobytes()) != cap["state_sha256"]:
                    raise ValueError("Invalid paired state")
                if [sha(p.read_text(encoding="utf-8").encode()) for p in paths] != cap["bddl_sha256_lf"]:
                    raise ValueError("Invalid paired BDDL")
                states[s, n] = state
        live_views = {}
        if protocol.get("mode") == "format_followup":
            from acaa_goal03.standard_language_normalization import normalize
            jobs = []
            for s in SKILLS:
                for n in SEEDS:
                    for v in (0, 1):
                        if s == "pick" and v == 0:
                            jobs.append(("OFFICIAL", s, n, "reference", v))
                        for f in FAMILIES:
                            for a in ("G", "G+"):
                                raw = generations[s, n, f, v, a]["final_text"]
                                if normalize(raw) != raw:
                                    jobs.append(("N" + a, s, n, f, v))
            if len(jobs) != protocol["planned_episodes"]:
                raise ValueError("Unexpected followup membership")
        else:
            conditions = [("B2", "reference")] + [(a, f) for a in ("G+", "C", "G") for f in FAMILIES]
            jobs = [(a, s, n, f, v) for s in SKILLS for n in SEEDS for v in (0, 1) for a, f in conditions]
        env, env_key = None, None
        with gzip.open(run / "episodes.jsonl.gz", "xt", encoding="utf-8") as out:
            def write(row):
                out.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                out.flush()
            for i, (arm, skill, seed, family, variant) in enumerate(jobs):
                if i % 12 == 0:
                    guard.check_storage(own, peer, args.reserved_bytes, 0)
                start, traced = time.perf_counter(), None
                row = dict(arm=arm, skill=skill, seed=seed, family=family, variant=variant)
                try:
                    suite = "libero_spatial" if skill == "pick" else "libero_goal"
                    cfg.task_suite_name = suite
                    module.check_unnorm_key(cfg, model)
                    expected_key = suite + "_no_noops"
                    if cfg.unnorm_key != expected_key:
                        raise ValueError("Unexpected skill normalization")
                    row["unnorm_key"] = cfg.unnorm_key
                    paths, goals = pairs[skill]
                    if arm == "OFFICIAL":
                        from acaa_goal03.skill_contexts import reference
                        from acaa_goal03.libero_cases import section
                        entry = registry["tasks"]["3"]
                        original = libero / "libero/libero/bddl_files/libero_spatial" / (entry["source_name"] + ".bddl")
                        language = section(original.read_text(encoding="utf8"), "language")
                        text = language[len("(:language"): -1].strip()
                        ref = reference(skill, variant)
                    elif arm == "B2":
                        from acaa_goal03.skill_contexts import reference
                        text = ref = reference(skill, variant)
                    else:
                        k = (skill, seed, family, variant)
                        _, ref, _ = context_fixture(skill, family, variant, seed)
                        if controls[k]["F"] != ref or controls[k]["T"] != ref:
                            raise ValueError("Reference mismatch")
                        if arm == "C":
                            text = controls[k]["C"]
                        else:
                            source_arm = arm[1:] if arm in ("NG", "NG+") else arm
                            gen = generations[(*k, source_arm)]
                            if gen["status"] != "completed" or gen["image_sha256"] != frames[skill, seed]["aligned_png_sha256"]:
                                raise ValueError("Unaligned generated text")
                            text = gen["final_text"]
                            if arm in ("NG", "NG+"):
                                from acaa_goal03.standard_language_normalization import normalize
                                row["raw_text"] = text
                                text = normalize(text)
                    row.update(text=text, reference=ref)
                    if env is None:
                        env = OffScreenRenderEnv(bddl_file_name=str(paths[variant]),
                            camera_names=["agentview", "robot0_eye_in_hand"],
                            camera_heights=cfg.env_img_res, camera_widths=cfg.env_img_res)
                        env_key = (skill, seed, variant)
                    if env_key != (skill, seed, variant):
                        raise ValueError("Unexpected environment reuse")
                    traced = SampleTrace(env)
                    checked = False
                    def prepare(obs):
                        nonlocal checked
                        if not checked:
                            primary = np.ascontiguousarray(utils.get_libero_image(obs))
                            wrist = np.ascontiguousarray(utils.get_libero_wrist_image(obs))
                            prop = np.concatenate((obs["robot0_eef_pos"],
                                utils.quat2axisangle(obs["robot0_eef_quat"].copy()),
                                obs["robot0_gripper_qpos"]))
                            actual = (sha(env.get_sim_state().tobytes()), sha(primary.tobytes()),
                                      sha(wrist.tobytes()), sha(prop.tobytes()))
                            view = views[skill, seed, variant]
                            expected_view = tuple(view[k] for k in ("stabilized_state_sha256",
                                "official_primary_sha256", "official_wrist_sha256", "official_proprio_sha256"))
                            cap = captures[skill, seed]["variants"][variant]
                            with Image.open(CAPTURE / cap["image_file"]) as im:
                                historical = np.asarray(im.convert("RGB")).copy()[:, ::-1]
                            delta = np.abs(primary.astype("int16") - historical.astype("int16"))
                            mae = float(delta.mean())
                            fraction = float(np.count_nonzero(delta) / delta.size)
                            if mae > protocol["primary_mae_max"] or fraction > protocol["primary_changed_fraction_max"]:
                                raise ValueError("Primary image exceeds registered tolerance")
                            scene = (skill, seed)
                            if scene not in live_views:
                                live_views[scene] = actual
                            if actual != live_views[scene]:
                                raise ValueError("Live paired observation mismatch")
                            row["view_comparison"] = {"historical_exact": actual == expected_view,
                                "primary_mae": mae, "primary_changed_fraction": fraction,
                                "primary_max_difference": int(delta.max()),
                                "live_fingerprints": list(actual)}
                            checked = True
                            row["initial_view_verified"] = True
                        return module.prepare_observation(obs, resize)
                    result = run_exclusive(cfg, traced, states[skill, seed].copy(), text,
                        goals[variant], goals[1-variant], prepare, infer, module.process_action,
                        utils.get_libero_dummy_action, 220 if skill == "pick" else 300)
                    row.update(result, status="completed")
                except Exception as exc:
                    row.update(status="error", error_type=type(exc).__name__)
                    traceback.print_exc(file=sys.stderr)
                finally:
                    next_key = None if i + 1 == len(jobs) else (jobs[i+1][1], jobs[i+1][2], jobs[i+1][4])
                    if env is not None and (row.get("status") == "error" or next_key != env_key):
                        env.close()
                        env, env_key = None, None
                row["seconds"] = time.perf_counter() - start
                row["trace"] = traced.samples if traced is not None else []
                write(row)
                event("episode", number=i+1, total=len(jobs), arm=arm, skill=skill, seed=seed,
                      variant=variant, status=row["status"], success=row.get("success"),
                      seconds=round(row["seconds"], 3))
                if row["status"] != "completed":
                    raise RuntimeError("Episode error; preserve evidence and diagnose")
        event("complete", episodes=len(jobs), output_sha256=hashlib.sha256(
            (run / "episodes.jsonl.gz").read_bytes()).hexdigest(),
            max_gpu_allocated_bytes=deps.torch.cuda.max_memory_allocated(),
            storage=guard.check_storage(own, peer, args.reserved_bytes, 0))


def main():
    p = argparse.ArgumentParser()
    for name in ("project-root", "peer-root", "personal-root", "deployment", "run-dir"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--reserved-bytes", type=int, required=True)
    p.add_argument("--reserved-uuid", action="append", default=[])
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if not args.execute:
        p.error("Execution requires --execute")
    execute(args)


if __name__ == "__main__":
    main()
