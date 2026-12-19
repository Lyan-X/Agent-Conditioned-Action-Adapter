"""Audit paired OpenVLA-OFT evidence without loading a model."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

from .openvla_bridge import OFT_COMMIT, TRANSFORMERS_COMMIT, LIBERO_COMMIT

MODEL_REVISION = "638918f3d1c2e43a39a8a20772bdb8b91835e4b7"
HASH = re.compile(r"[0-9a-f]{64}\Z")
TOLERANCE = 1e-6


def valid_hash(value):
    return isinstance(value, str) and HASH.fullmatch(value) is not None


def vector(value, size):
    return (isinstance(value, list) and len(value) == size and
            all(type(x) in (int, float) and math.isfinite(x) for x in value))


def difference(a, b, tolerance=TOLERANCE, path=()):
    """Return the first differing location. Shape and non-finite values are checked separately."""
    if isinstance(a, list) and isinstance(b, list):
        for i, (x, y) in enumerate(zip(a, b)):
            result = difference(x, y, tolerance, path + (i,))
            if result is not None:
                return result
        return list(path + (min(len(a), len(b)),)) if len(a) != len(b) else None
    if type(a) in (int, float) and type(b) in (int, float):
        return None if abs(a - b) <= tolerance else list(path)
    return None if a == b else list(path)


def episode_error(row):
    if row.get("status") != "completed":
        return "episode_not_completed"
    if type(row.get("success")) is not bool:
        return "invalid_outcome"
    if not valid_hash(row.get("first_observation_sha256")):
        return "invalid_first_observation_hash"
    block = row.get("first_block")
    if not isinstance(block, list) or len(block) != 8 or not all(vector(a, 7) for a in block):
        return "invalid_first_block"
    trace = row.get("trace")
    if not isinstance(trace, list) or len(trace) <= 10:
        return "invalid_trace"
    for step in trace:
        if (not isinstance(step, dict) or not vector(step.get("action"), 7) or
                type(step.get("done")) is not bool or
                (step.get("eef_position") is not None and not vector(step["eef_position"], 3)) or
                "eef_position" not in step):
            return "invalid_trace_step"
    return None


def compare_episode(left, right, tolerance=TOLERANCE):
    errors = [episode_error(left), episode_error(right)]
    if any(errors):
        return {"comparable": False, "parity": False, "reason": "invalid_episode", "errors": errors}
    if left["first_observation_sha256"] != right["first_observation_sha256"]:
        return {"comparable": False, "parity": False, "reason": "initial_observation_mismatch"}
    block_diff = difference(left["first_block"], right["first_block"], tolerance)
    trace_diff = None
    for i, (a, b) in enumerate(zip(left["trace"], right["trace"])):
        for field in ("action", "eef_position", "done"):
            delta = difference(a[field], b[field], tolerance)
            if delta is not None:
                trace_diff = {"step": i, "field": field, "index": delta}
                break
        if trace_diff is not None:
            break
    if trace_diff is None and len(left["trace"]) != len(right["trace"]):
        trace_diff = {"step": min(len(left["trace"]), len(right["trace"])), "field": "length"}
    outcome_equal = left["success"] == right["success"]
    return {"comparable": True, "parity": block_diff is None and trace_diff is None and outcome_equal,
            "first_block_difference": block_diff, "first_trace_difference": trace_diff,
            "outcome_equal": outcome_equal}


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def index_native(rows, arm, suite, expected):
    sessions = [r for r in rows if r.get("type") == "session"]
    errors, indexed = [], {}
    if len(sessions) != 1 or not rows or rows[0].get("type") != "session":
        errors.append("invalid_session_count_or_order")
    session = sessions[0] if sessions else {}
    pinned = {"arm": arm, "suite": suite, "model_revision": MODEL_REVISION,
              "source": OFT_COMMIT, "transformers_source": TRANSFORMERS_COMMIT,
              "libero_source": LIBERO_COMMIT}
    for key, value in pinned.items():
        if session.get(key) != value:
            errors.append("session_" + key)
    if not isinstance(session.get("unnorm_key"), str) or not session["unnorm_key"]:
        errors.append("session_unnorm_key")
    for row in rows:
        if row.get("type") == "session":
            continue
        if row.get("type") != "episode" or row.get("arm") != arm or row.get("suite") != suite:
            errors.append("unexpected_record")
            continue
        if type(row.get("task_id")) is not int or type(row.get("state_id")) is not int:
            errors.append("invalid_key_type")
            continue
        key = (row["task_id"], row["state_id"])
        if key not in expected:
            errors.append("unexpected_key")
        elif key in indexed:
            errors.append("duplicate_key")
        else:
            indexed[key] = row
    if set(indexed) != expected:
        errors.append("missing_keys")
    return session, indexed, sorted(set(errors))


def processor_ok(row):
    calls = row.get("processor_calls")
    return (isinstance(calls, list) and len(calls) > 0 and len(calls) % 2 == 0 and
            all(isinstance(c, dict) and c.get("matches_untruncated_text") is True and
                type(c.get("actual_tokens")) is int and c["actual_tokens"] > 0 and
                c.get("untruncated_text_tokens") == c["actual_tokens"] for c in calls))


def audit_native(left, right, suite="libero_spatial", tolerance=TOLERANCE):
    expected = {(task, state) for task in range(10) for state in (0, 1)}
    s0, a, e0 = index_native(left, "B0", suite, expected)
    s1, b, e1 = index_native(right, "B1", suite, expected)
    errors = ["B0:" + e for e in e0] + ["B1:" + e for e in e1]
    if s0.get("unnorm_key") != s1.get("unnorm_key"):
        errors.append("different_unnorm_key")
    if errors:
        return {"scope": "native_checkpoint_B0_B1", "suite": suite, "tolerance": tolerance,
                "coverage_errors": errors, "expected_pairs": len(expected), "pairs": [],
                "comparable_pairs": 0, "parity_pairs": 0, "passed": False}
    pairs = []
    for key in sorted(set(a) & set(b)):
        x, y = a[key], b[key]
        if (not valid_hash(x.get("initial_state_sha256")) or
                x.get("initial_state_sha256") != y.get("initial_state_sha256") or
                not isinstance(x.get("text"), str) or not x["text"].strip() or x["text"] != y.get("text")):
            result = {"comparable": False, "parity": False, "reason": "state_or_instruction_mismatch"}
        elif not processor_ok(x) or not processor_ok(y):
            result = {"comparable": False, "parity": False, "reason": "processor_audit_failed"}
        else:
            result = compare_episode(x, y, tolerance)
        pairs.append(dict(result, task_id=key[0], state_id=key[1]))
    return {"scope": "native_checkpoint_B0_B1", "suite": suite, "tolerance": tolerance,
            "coverage_errors": errors, "expected_pairs": len(expected), "pairs": pairs,
            "comparable_pairs": sum(p["comparable"] for p in pairs),
            "parity_pairs": sum(p["parity"] for p in pairs),
            "passed": not errors and len(pairs) == len(expected) and all(p["parity"] for p in pairs)}


def audit_cpu_smoke(rows):
    """Recalculate the archived random-model smoke. Never represents a native checkpoint run."""
    if (len(rows) != 12 or rows[0].get("scope") != "random_tiny_cpu_procedural_only" or
            rows[0].get("pretrained_model") is not False or
            rows[0].get("official_initial_states_opened") is not False or
            rows[-1].get("type") != "summary"):
        raise ValueError("Unexpected CPU smoke scope or coverage")
    tasks = rows[1:-1]
    if [r.get("task_id") for r in tasks] != list(range(10)) or any(r.get("type") != "task" for r in tasks):
        raise ValueError("Unexpected CPU smoke task IDs")
    pairs = []
    for row in tasks:
        arms = row["arms"]
        normalized = []
        for arm in ("B0", "B1"):
            record = arms[arm]
            normalized.append(dict(record.get("result", {}), status=record["status"], trace=record["trace"]))
        result = compare_episode(*normalized)
        result["queries_equal"] = arms["B0"]["queries"] == arms["B1"]["queries"]
        result["parity"] = result["parity"] and result["queries_equal"]
        pairs.append(dict(result, task_id=row["task_id"]))
    return {"scope": "random_tiny_cpu_procedural_only", "pairs": pairs,
            "comparable_pairs": sum(p["comparable"] for p in pairs),
            "parity_pairs": sum(p["parity"] for p in pairs),
            "passed": all(p["parity"] for p in pairs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    native = sub.add_parser("native")
    native.add_argument("b0")
    native.add_argument("b1")
    native.add_argument("--suite", default="libero_spatial")
    cpu = sub.add_parser("cpu-smoke")
    cpu.add_argument("run")
    args = parser.parse_args()
    if args.mode == "native":
        result = audit_native(read_rows(args.b0), read_rows(args.b1), args.suite)
    else:
        result = audit_cpu_smoke(read_rows(args.run))
    result["input_sha256"] = {
        key: hashlib.sha256(Path(getattr(args, key)).read_bytes()).hexdigest()
        for key in (("b0", "b1") if args.mode == "native" else ("run",))}
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
