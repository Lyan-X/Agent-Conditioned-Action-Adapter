"""Measure a real S2-to-S1 pipeline on a single GPU with bounded S2 CPU offload."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from acaa_goal03 import context_runtime as runtime
from acaa_goal03.libero_cases import make_case
from acaa_goal03.openvla_bridge import TraceEnv
from acaa_goal03.paired_sim import run_exclusive

SCHEDULE = ((3, 0, "C1"), (5, 0, "C3"), (6, 0, "C5"))


def read_wire(proc):
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("Timing worker exited before replying")
    return json.loads(line)


def replay_timing(arm, manifest, registry, candidate_dir, evidence, exclusions, records,
                  get_state, open_env, cfg, prepare, infer, process, dummy, max_steps, write):
    if arm != "F":
        raise ValueError("Timing requires the controlled launch entry")
    layouts = runtime.validate_manifest(manifest, registry, evidence, exclusions)
    by_id = {(r["task_id"], r["state_id"]): r for r in layouts}
    capture = Path(os.environ["ACAA_CAPTURE_DIR"]).resolve(strict=True)
    details = Path(os.environ["ACAA_TIMING_DETAILS"]).resolve()
    if details.exists():
        raise FileExistsError("Timing details already exist")
    executable = Path(os.environ["ACAA_S2_PYTHON"])
    worker = Path(__file__).resolve().with_name("worker.py")
    if not executable.is_file() or not worker.is_file():
        raise ValueError("Missing timing worker")
    proc = subprocess.Popen([str(executable), "-B", str(worker)], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True, encoding="utf8", bufsize=1)
    try:
        ready = read_wire(proc)
        if ready.get("event") != "ready":
            raise ValueError("Unexpected worker handshake")
        with details.open("x", encoding="utf8") as out:
            out.write(json.dumps({"type": "session", "worker": ready,
                                  "schedule": SCHEDULE, "scope": "single GPU with S2 CPU offload"}) + "\n")
            out.flush()
            for task, state_id, family in SCHEDULE:
                row = by_id[task, state_id]
                paths, predicates = runtime.bddl_paths(registry, candidate_dir, task)
                state = get_state(task, state_id)
                for strong in (False, True):
                    case = make_case(task, state_id, family, 0)
                    env = open_env(paths[0])
                    traced = TraceEnv(env)
                    first_seconds = policy_seconds = None
                    try:
                        started = time.perf_counter()
                        request = {"task": task, "state": state_id, "family": family, "variant": 0,
                                   "strong": strong, "image_sha256": row["s2_image_sha256"]}
                        proc.stdin.write(json.dumps(request) + "\n")
                        proc.stdin.flush()
                        reply = read_wire(proc)
                        s2_seconds = time.perf_counter() - started
                        if reply.get("event") != "generation":
                            raise ValueError("Unexpected worker response")
                        generation = reply["result"]
                        text = generation["final_text"] if generation["status"] == "completed" else ""
                        def timed_infer(obs, text):
                            nonlocal first_seconds, policy_seconds
                            begin = time.perf_counter()
                            actions = list(infer(obs, text))
                            if first_seconds is None:
                                policy_seconds = time.perf_counter() - begin
                                first_seconds = time.perf_counter() - started
                            return actions
                        if text:
                            outcome = run_exclusive(cfg, traced, state, text, predicates[0], predicates[1],
                                prepare, timed_infer, process, dummy, max_steps, evaluate=env.env._eval_predicate)
                            if outcome.get("first_observation_sha256") != row["initial_observation_sha256"]:
                                raise ValueError("Timing observation differs from capture")
                        else:
                            outcome = {"success": False, "failure": "upstream_no_text", "steps": 0}
                        elapsed = time.perf_counter() - started
                        result = {"type": "context_episode", "arm": "E2E", "family": family,
                            "layout": case.layout, "variant": 0, "task_id": task, "state_id": state_id,
                            "text": text, **{k: row[k] for k in ("initial_state_sha256",
                                "initial_observation_sha256", "initial_relations_sha256", "initial_relation_audit")},
                            **outcome, "status": "completed", "seconds": elapsed, "trace": traced.trace, "events": {}}
                        write(result)
                        detail = {"type": "timing", "layout": case.layout, "family": family, "variant": 0,
                            "prompt": "G+" if strong else "G", "generation": generation,
                            "s2_wall_seconds": s2_seconds, "s1_first_call_seconds": policy_seconds,
                            "first_action_seconds": first_seconds, "pipeline_seconds": elapsed,
                            "prior_text_matches": text == runtime.generation_index(
                                records, row, family, case.layout, 0, "G+" if strong else "G"),
                            "success": outcome["success"], "failure": outcome.get("failure")}
                        out.write(json.dumps(detail, ensure_ascii=True, allow_nan=False) + "\n")
                        out.flush()
                    finally:
                        env.close()
    finally:
        if proc.stdin:
            proc.stdin.close()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=20)


def main():
    from acaa_goal03 import verified_development_openvla
    original = runtime.replay
    try:
        runtime.replay = replay_timing
        verified_development_openvla.main()
    finally:
        runtime.replay = original


if __name__ == "__main__":
    main()
