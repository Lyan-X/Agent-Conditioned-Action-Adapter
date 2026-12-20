"""Probe official-style language on the exposed development layouts.

Run with the verified development entry and its normal resource guards.
The pilot changes only the wording supplied to the policy.
"""
import sys

from acaa_goal03 import context_runtime as runtime
from acaa_goal03.benchmark import structured_trace
from acaa_goal03.libero_cases import make_case
from acaa_goal03.paired_sim import run_exclusive
from acaa_goal03.telemetry import ContextTraceEnv, summarize_events


def official_text(target, destination):
    if not target or destination != "the plate":
        raise ValueError("Unsupported official-style task")
    return "pick up " + target + " and place it on " + destination


def official_reference(case, arm):
    if arm == "F":
        return official_text(case.expected_target, case.expected_destination)
    if arm == "T":
        target, destination, _ = structured_trace(case)
        return official_text(target, destination)
    raise ValueError("Official-style reference supports F and T")


def replay_pilot(arm, manifest, registry, candidate_dir, evidence, exclusions, records,
                 get_state, open_env, cfg, prepare, infer, process, dummy, max_steps, write):
    if arm != "F":
        raise ValueError("The wording pilot requires the reference arm")
    layouts = runtime.validate_manifest(manifest, registry, evidence, exclusions)
    for row in layouts:
        task, state_id = row["task_id"], row["state_id"]
        paths, predicates = runtime.bddl_paths(registry, candidate_dir, task)
        state = get_state(task, state_id)
        snap, _ = runtime.snapshot_pair(open_env, paths, predicates, state, cfg, prepare, dummy)
        if any(row[k] != v for k, v in snap.items()):
            raise ValueError("Pilot scene differs from development manifest")
        for variant in (0, 1):
            case = make_case(task, state_id, "C1", variant)
            text = official_reference(case, "F")
            result = {"type": "context_episode", "arm": "P", "family": "C1",
                      "layout": case.layout, "variant": variant, "task_id": task,
                      "state_id": state_id, "text": text, **snap}
            env = traced = None
            import time
            start = time.perf_counter()
            try:
                env = open_env(paths[variant])
                traced = ContextTraceEnv(env, [p[1] for p in predicates], predicates[0][2])
                outcome = run_exclusive(cfg, traced, state, text, predicates[variant],
                    predicates[1-variant], prepare, infer, process, dummy, max_steps,
                    evaluate=env.env._eval_predicate)
                first = outcome.get("first_observation_sha256")
                if first is not None and first != row["initial_observation_sha256"]:
                    raise ValueError("Pilot initial observation mismatch")
                result.update(outcome, status="completed")
            except Exception as exc:
                result.update(status="error", success=False, error=repr(exc))
            finally:
                if env is not None:
                    env.close()
            result["seconds"] = time.perf_counter() - start
            result["trace"] = [] if traced is None else traced.trace
            result["events"] = summarize_events(result["trace"], cfg.num_steps_wait,
                                                  [p[1] for p in predicates])
            write(result)


def main():
    from acaa_goal03 import verified_development_openvla
    original = runtime.replay
    try:
        runtime.replay = replay_pilot
        verified_development_openvla.main()
    finally:
        runtime.replay = original


if __name__ == "__main__":
    main()
