"""Audit and summarize the exposed development context experiment."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import statistics

from .benchmark import baseline_text, structured_trace
from .context_runtime import canonical_json_hash
from .context_suite_s2_review import dependency_linked
from .development_context import validate_development_manifest
from .libero_cases import make_case
from .official_language_probe import official_reference
from .language_normalization import normalize
from . import fast_rua, oft_checkpoint_audit, openvla_bridge

FAMILIES = ("C1", "C3", "C5")
ARMS = ("U", "F", "T", "C", "G", "G+", "GN", "GN+")
EVENTS = ("first_approach", "first_contact", "first_grasp", "first_lift", "first_placement")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def evidence(directory, arm):
    label = arm.replace("+", "plus")
    base = Path(directory) / "runs" / ("openvla_development_001_" + label)
    packed = base.with_suffix(".jsonl.gz").read_bytes()
    meta = read_json(base.with_suffix(".manifest.json"))
    raw = gzip.decompress(packed)
    rows = [json.loads(line) for line in raw.decode("utf8").splitlines() if line.strip()]
    if (sha(packed) != meta["gzip_sha256"] or sha(raw) != meta["public_jsonl_sha256"]
            or len(rows) != meta["rows"]):
        raise ValueError("Evidence checksum or count mismatch for " + arm)
    return rows, meta


def language_screen(text, case, alternate):
    """Post-hoc literal screen for the fixed descriptions in this development run."""
    if not isinstance(text, str) or not text.strip():
        return "no_text"
    s = text.lower()
    if re.search(r"\b(not|never|don't|instead of|rather than|except)\b", s):
        return "review"
    right, wrong = case.expected_target.lower() in s, alternate.lower() in s
    destination = bool(re.search(r"\b(?:onto|to|on|in|into)\s+the\s+plate\b", s))
    if right and wrong:
        return "review"
    if wrong:
        return "wrong_target"
    if right and destination:
        return "complete"
    return "partial"


def tool_screen(row, case):
    _, _, expected = structured_trace(case)
    legal = {r["name"]: r for r in expected}
    counts = Counter()
    for call in row.get("tools", []):
        if call.get("kind") == "submission":
            counts["submissions"] += 1
            continue
        counts["attempted"] += 1
        name = call.get("name")
        ref = legal.get(name)
        if (not call.get("error") and ref is not None and
                all(call.get(k) == ref[k] for k in ("name", "arguments", "result"))):
            counts["valid_required_calls"] += 1
        else:
            counts["invalid_calls"] += 1
    return counts, dependency_linked(row, expected)


def stable_events(trace, objects, wait_steps=10):
    """Recompute lift relative to the stabilized scene, using saved positions."""
    events = dict.fromkeys(EVENTS)
    events["telemetry_errors"] = 0
    if len(trace) < wait_steps or wait_steps < 1:
        return events
    baseline = trace[wait_steps-1].get("objects", {})
    for i, step in enumerate(trace[wait_steps:]):
        if "telemetry_error_redacted" in step or "telemetry_error" in step:
            events["telemetry_errors"] += 1
        matches = defaultdict(list)
        for name in objects:
            d = step.get("objects", {}).get(name)
            if not d or name not in baseline:
                continue
            lift = d["position"][2] - baseline[name]["position"][2]
            flags = {"first_approach": d["eef_distance"] <= .05,
                "first_contact": d["gripper_contact"], "first_grasp": d["grasp_proxy"],
                "first_lift": lift >= .03 and d["grasp_proxy"],
                "first_placement": d["on_destination"]}
            for event, match in flags.items():
                if match:
                    matches[event].append(name)
        for event, names in matches.items():
            if events[event] is None:
                events[event] = ({"step": i, "object": names[0]} if len(names) == 1 else
                                 {"step": i, "object": "ambiguous", "objects": sorted(names)})
    return events


def quantile(values, p):
    ordered = sorted(values)
    if not ordered:
        return None
    i = (len(ordered) - 1) * p
    lo, hi = math.floor(i), math.ceil(i)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (i - lo)


def paired_difference(left, right):
    """Difference right minus left. Resample complete layouts, retaining all pairs."""
    if left.keys() != right.keys() or not left:
        raise ValueError("Pair keys differ")
    clusters = defaultdict(list)
    for key in left:
        clusters[key[0]].append(int(right[key]) - int(left[key]))
    means = [statistics.mean(v) for v in clusters.values()]
    # The present protocol has four equal-sized layout clusters.
    if len(set(map(len, clusters.values()))) != 1 or len(means) > 5:
        raise ValueError("Unexpected layout cluster structure")
    draws = [statistics.mean(means[i] for i in indices)
             for indices in itertools.product(range(len(means)), repeat=len(means))]
    return {"pairs": len(left), "layouts": len(means),
            "both_success": sum(left[k] and right[k] for k in left),
            "gain": sum(not left[k] and right[k] for k in left),
            "loss": sum(left[k] and not right[k] for k in left),
            "neither": sum(not left[k] and not right[k] for k in left),
            "difference": statistics.mean(int(right[k]) - int(left[k]) for k in left),
            "layout_bootstrap_95_percentile": [quantile(draws, .025), quantile(draws, .975)]}


def analyze(directory, arms=ARMS):
    directory = Path(directory)
    registry = read_json(directory / "candidate_registry.json")
    manifest = read_json(directory / "DEVELOPMENT_001_MANIFEST.json")
    exclusions = read_json(directory / "DEVELOPMENT_001_EXCLUSIONS.json")
    layouts = validate_development_manifest(manifest, registry, exclusions=exclusions)
    by_layout = {("libero_spatial_t%d_s%d" % (r["task_id"], r["state_id"])): r for r in layouts}
    expected_keys = {(layout, f, v) for layout in by_layout for f in FAMILIES for v in (0, 1)}
    s2, s2_meta = evidence(directory, "S2")
    if (s2[0].get("record_type") != "session" or s2[0].get("model_revision") != fast_rua.MODEL_REVISION
            or s2[0].get("model_sha256") != fast_rua.MODEL_SHA256):
        raise ValueError("Unexpected S2 checkpoint")
    if s2[0].get("manifest_sha256") != canonical_json_hash(manifest):
        raise ValueError("S2 manifest fingerprint mismatch")
    generated, s2_counts, s2_records = {}, {}, []
    for row in s2[1:]:
        key = (row["layout"], row["family"], row["variant"])
        arm = row["arm"]
        if key not in expected_keys or arm not in ("G", "G+") or (key, arm) in generated:
            raise ValueError("Unexpected S2 case")
        layout = by_layout[key[0]]
        if row["image_sha256"] != layout["s2_image_sha256"]:
            raise ValueError("S2 image mismatch")
        case = make_case(layout["task_id"], layout["state_id"], key[1], key[2])
        alternate = make_case(layout["task_id"], layout["state_id"], key[1], 1-key[2]).expected_target
        label = language_screen(row["final_text"] if row["status"] == "completed" else "", case, alternate)
        calls, linked = tool_screen(row, case)
        generated[key, arm] = row["final_text"] if row["status"] == "completed" else ""
        for group in (arm, arm + "/" + key[1]):
            count = s2_counts.setdefault(group, Counter())
            count["attempts"] += 1
            count["status_" + row["status"]] += 1
            count["language_" + label] += 1
            count["linked_tool_trace"] += linked
            count["joint_complete"] += linked and label == "complete"
            count.update({"tool_" + k: v for k, v in calls.items()})
        s2_records.append({"layout": key[0], "family": key[1], "variant": key[2], "arm": arm,
                           "status": row["status"], "language": label, "linked_tool_trace": linked,
                           "tool_counts": dict(calls)})
    if set(generated) != {(k, a) for k in expected_keys for a in ("G", "G+")}:
        raise ValueError("Incomplete S2 cases")
    outcomes, summaries, details, sources = {}, {}, {}, {"S2": s2_meta["source_sha256"]}
    for arm in arms:
        if arm not in ARMS:
            raise ValueError("Unknown arm")
        rows, meta = evidence(directory, arm)
        sources[arm] = meta["source_sha256"]
        source_arm = {"GN": "G", "GN+": "G+"}.get(arm, arm)
        if rows[0].get("type") != "session" or rows[0].get("arm") != source_arm:
            raise ValueError("S1 session mismatch")
        if (rows[0].get("model_revision") != oft_checkpoint_audit.REVISION
                or rows[0].get("source") != openvla_bridge.OFT_COMMIT
                or rows[0].get("transformers_source") != openvla_bridge.TRANSFORMERS_COMMIT
                or rows[0].get("libero_source") != openvla_bridge.LIBERO_COMMIT):
            raise ValueError("Unexpected S1 checkpoint or source")
        cases, group_counts, timing = {}, {}, []
        details[arm] = {}
        for row in rows[1:]:
            key = (row["layout"], row["family"], row["variant"])
            if key not in expected_keys or key in cases or row.get("arm") != arm:
                raise ValueError("Unexpected S1 episode")
            layout = by_layout[key[0]]
            if (row["task_id"], row["state_id"]) != (layout["task_id"], layout["state_id"]):
                raise ValueError("S1 layout mismatch")
            for field in ("initial_state_sha256", "initial_observation_sha256",
                          "initial_relations_sha256", "initial_relation_audit"):
                if row.get(field) != layout[field]:
                    raise ValueError("S1 initial condition mismatch: " + field)
            case = make_case(layout["task_id"], layout["state_id"], key[1], key[2])
            if arm in ("GN", "GN+"):
                expected_text = normalize(generated[key, source_arm])
            elif arm in ("G", "G+"):
                expected_text = generated[key, arm]
            else:
                expected_text = baseline_text(case, arm)
            if row.get("text") != expected_text:
                raise ValueError("S1 language provenance mismatch")
            if row.get("first_observation_sha256") not in (None, layout["initial_observation_sha256"]):
                raise ValueError("S1 first observation mismatch")
            success = row.get("success") is True and row.get("status") == "completed"
            cases[key] = success
            details[arm][key] = row
            expected_object = registry["tasks"][str(layout["task_id"])]["variants"][key[2]]["object"]
            other_object = registry["tasks"][str(layout["task_id"])]["variants"][1-key[2]]["object"]
            events = stable_events(row.get("trace", []), (expected_object, other_object))
            for group in (arm, arm + "/" + key[1]):
                count = group_counts.setdefault(group, Counter())
                count["attempts"] += 1
                count["success"] += success
                count["status_" + row["status"]] += 1
                count["failure_" + str(row.get("failure") or "none")] += 1
                for event in EVENTS:
                    value = events.get(event)
                    label = ("correct" if value and value["object"] == expected_object else
                             "wrong" if value and value["object"] == other_object else
                             "other" if value else "none")
                    count[event + "_" + label] += 1
                count["telemetry_errors"] += events["telemetry_errors"]
                count["legacy_lift_disagreements"] += ((row.get("events") or {}).get("first_lift") != events["first_lift"])
                calls = row.get("processor_calls") or []
                count["processor_calls"] += len(calls)
                count["token_mismatches"] += sum(c.get("matches_untruncated_text") is not True for c in calls)
            timing.append({"seconds": row["seconds"], "model_seconds": row.get("model_seconds", 0.0)})
        if cases.keys() != expected_keys:
            raise ValueError("Incomplete S1 episodes")
        paired = defaultdict(list)
        for (layout, family, variant), value in cases.items():
            paired[(layout, family)].append(value)
        group_counts[arm]["paired_manipulation_success"] = sum(all(v) for v in paired.values())
        group_counts[arm]["paired_manipulation_pairs"] = len(paired)
        outcomes[arm] = cases
        summaries[arm] = {"counts": {k: dict(v) for k, v in group_counts.items()},
                          "median_episode_seconds": statistics.median(r["seconds"] for r in timing),
                          "median_total_policy_seconds": statistics.median(r["model_seconds"] for r in timing)}
    comparisons = {}
    for left, right in (("U", "F"), ("F", "T"), ("T", "C"), ("F", "G"),
                        ("F", "G+"), ("G", "G+"), ("G", "GN"), ("G+", "GN+"), ("GN", "GN+")):
        if left in outcomes and right in outcomes:
            comparisons[left + "_to_" + right] = paired_difference(outcomes[left], outcomes[right])
    equivalence = {}
    if "F" in details and "T" in details:
        same_text = trace_parity = same_outcome = 0
        for key, left in details["F"].items():
            right = details["T"][key]
            same_text += left.get("text") == right.get("text")
            same_outcome += (left.get("success"), left.get("failure"), left.get("status")) == (
                right.get("success"), right.get("failure"), right.get("status"))
            trace_parity += openvla_bridge.compare_traces(left.get("trace", []), right.get("trace", []), 1e-6) is None
        equivalence = {"pairs": len(details["F"]), "same_text": same_text, "same_outcome": same_outcome,
                       "trace_parity_at_1e_6": trace_parity}
    reference = {}
    if any(a in outcomes for a in ("GN", "GN+")):
        probe = analyze_probe(directory)
        by_target = {(r["task"], r["state"], r["variant"]): r["success"] for r in probe["records"]}
        reused = {(layout, family, variant): by_target[(by_layout[layout]["task_id"],
                   by_layout[layout]["state_id"], variant)] for layout, family, variant in expected_keys}
        for arm in ("GN", "GN+"):
            if arm in outcomes:
                reference[arm] = paired_difference(reused, outcomes[arm])
        reference["note"] = "Official wording reference uses eight actual P episodes reused across three families."
    return {"scope": "Exposed development layouts only, one pinned checkpoint and deterministic decoding",
            "layout_count": len(layouts), "episodes_per_arm": len(expected_keys),
            "manifest_sha256": canonical_json_hash(manifest), "source_sha256": sources,
            "s2_counts": {k: dict(v) for k, v in s2_counts.items()}, "s2_records": s2_records,
            "s1": summaries, "paired_differences": comparisons, "F_T_equivalence": equivalence,
            "official_wording_reference": reference,
            "limitations": ["Language labels are a post-hoc literal screen of fixed target and destination phrases.",
                "Bootstrap resamples four layouts and is descriptive and unstable with so few clusters.",
                "Episode time includes simulation and telemetry; policy time excludes S2 generation.",
                "No independent holdout or hidden-state method is evaluated here."]}


def analyze_probe(directory):
    directory = Path(directory)
    registry = read_json(directory / "candidate_registry.json")
    manifest = read_json(directory / "DEVELOPMENT_001_MANIFEST.json")
    exclusions = read_json(directory / "DEVELOPMENT_001_EXCLUSIONS.json")
    layouts = validate_development_manifest(manifest, registry, exclusions=exclusions)
    by_id = {(r["task_id"], r["state_id"]): r for r in layouts}
    rows, meta = evidence(directory, "P")
    expected = {(t, s, v) for t, s in by_id for v in (0, 1)}
    native = [json.loads(line) for line in (directory / "runs/openvla_native_001_B1.jsonl").read_text(
        encoding="utf8").splitlines() if line.strip()]
    native_by_id = {(r["task_id"], r["state_id"]): r for r in native if r.get("type") == "episode"}
    seen, counts, records = set(), Counter(), []
    for row in rows[1:]:
        key = (row["task_id"], row["state_id"], row["variant"])
        if key not in expected or key in seen or row.get("arm") != "P":
            raise ValueError("Unexpected wording probe case")
        seen.add(key)
        task, state, variant = key
        layout = by_id[task, state]
        for field in ("initial_state_sha256", "initial_observation_sha256", "initial_relations_sha256"):
            if row.get(field) != layout[field]:
                raise ValueError("Probe initial condition mismatch")
        if row.get("text") != official_reference(make_case(task, state, "C1", variant), "F"):
            raise ValueError("Probe text mismatch")
        objects = [v["object"] for v in registry["tasks"][str(task)]["variants"]]
        events = stable_events(row.get("trace", []), objects)
        success = row.get("success") is True and row.get("status") == "completed"
        group = "variant_" + str(variant)
        counts[group + "_attempts"] += 1
        counts[group + "_success"] += success
        counts["attempts"] += 1
        counts["success"] += success
        counts["failure_" + str(row.get("failure") or "none")] += 1
        parity = None
        if variant == 0:
            original = native_by_id[task, state]
            parity = (row["text"] == original["text"]
                and row.get("first_observation_sha256") == original.get("first_observation_sha256")
                and success == original.get("success")
                and openvla_bridge.compare_traces(row.get("trace", []), original.get("trace", []), 1e-6) is None)
            counts["native_original_trace_parity"] += parity
        records.append({"task": task, "state": state, "variant": variant, "success": success,
                        "failure": row.get("failure"), "stable_events": events, "native_trace_parity": parity})
    if seen != expected:
        raise ValueError("Incomplete wording probe")
    return {"scope": "Post-hoc official wording pilot on exposed development scenes",
            "source_sha256": meta["source_sha256"], "counts": dict(counts), "records": records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", default="research/goal03_language")
    parser.add_argument("--output", required=True)
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    result = analyze_probe(args.directory) if args.probe else analyze(args.directory, tuple(args.arms.split(",")))
    with Path(args.output).open("x", encoding="utf8", newline=chr(10)) as out:
        json.dump(result, out, indent=2, sort_keys=True, allow_nan=False)
        out.write(chr(10))


if __name__ == "__main__":
    main()
