"""Paired language-interface pilot for an official drawer initial state."""
import argparse
import json
import os
from pathlib import Path
import time

from acaa_goal03.openvla_bridge import TraceEnv
from acaa_goal03.paired_sim import run_exclusive

LEVELS = ("middle", "top")
GOALS = tuple(["open", "wooden_cabinet_1_" + level + "_region"] for level in LEVELS)


def drawer_text(level):
    if level not in LEVELS:
        raise ValueError("Unknown drawer")
    return "open the " + level + " drawer of the cabinet"


def context_text(variant, family):
    if variant not in (0, 1) or family not in ("C1", "C3", "C5"):
        raise ValueError("Invalid drawer context")
    level = LEVELS[variant]
    calls = []
    if family == "C1":
        order = {"drawer": level, "operation": "open"}
        calls.append({"name": "lookup_order", "arguments": {"order_id": "current"}, "result": order})
    elif family == "C3":
        order = {"drawer_id": str(101 + variant)}
        calls.append({"name": "lookup_order", "arguments": {"order_id": "current"}, "result": order})
        result = {"drawer": level, "operation": "open"}
        calls.append({"name": "lookup_drawer", "arguments": {"drawer_id": order["drawer_id"]}, "result": result})
    else:
        history = ["Open the " + LEVELS[1-variant] + " drawer of the cabinet.",
                   "Change the drawer to " + level + ". Keep the operation unchanged."]
        return "\n".join(["user: " + t for t in history] + ["user: Execute now."]), []
    return "\n".join(["user: Execute now."] + [json.dumps(c, sort_keys=True) for c in calls]), calls


def replay(cfg, env, state, native_text, prepare, infer, process, dummy, max_steps):
    output = Path(os.environ["ACAA_DRAWER_OUTPUT"]).resolve()
    root = Path(os.environ["ACAA_DRAWER_ROOT"]).resolve(strict=True)
    if root not in output.parents or output.exists():
        raise ValueError("Drawer output must be a new authorized file")
    if native_text.strip().lower() != drawer_text("middle"):
        raise ValueError("Unexpected official drawer task")
    base = env.env if isinstance(env, TraceEnv) else env
    observed = None
    with output.open("x", encoding="utf8") as out:
        for variant, level in enumerate(LEVELS):
            for arm in ("U", "F", "C1", "C3", "C5"):
                if arm == "U":
                    text, calls = "Execute now.", []
                elif arm == "F":
                    text, calls = drawer_text(level), []
                else:
                    text, calls = context_text(variant, arm)
                traced = TraceEnv(base)
                start = time.perf_counter()
                try:
                    result = run_exclusive(cfg, traced, state, text, GOALS[variant], GOALS[1-variant],
                        prepare, infer, process, dummy, max_steps, evaluate=base.env._eval_predicate)
                    first = result.get("first_observation_sha256")
                    if first is not None:
                        if observed is None:
                            observed = first
                        if observed != first:
                            raise ValueError("Drawer observations differ across contexts")
                    row = {"type": "drawer_episode", "variant": variant, "arm": arm, "text": text,
                           "tool_trace": calls, "status": "completed", **result}
                except Exception as exc:
                    row = {"type": "drawer_episode", "variant": variant, "arm": arm,
                           "text": text, "tool_trace": calls, "status": "error",
                           "success": False, "error_type": type(exc).__name__}
                row.update(seconds=time.perf_counter() - start, trace=traced.trace)
                out.write(json.dumps(row, ensure_ascii=True, allow_nan=False) + "\n")
                out.flush()
    return {"success": False, "first_block": None, "first_observation_sha256": observed,
            "inference_seconds": 0.0}


def main():
    from acaa_goal03 import openvla_bridge, verified_openvla_nvidia
    original = openvla_bridge.run_thin
    try:
        openvla_bridge.run_thin = replay
        verified_openvla_nvidia.main()
    finally:
        openvla_bridge.run_thin = original


if __name__ == "__main__":
    main()
