"""Guarded context replay over official LIBERO environments.

All simulator and policy operations are injected. The caller owns the pinned
runtime, GPU preflight and resource allocation. No historical results are changed.
"""
import hashlib
import json
from pathlib import Path
import time

from acaa_goal03.benchmark import baseline_text
from acaa_goal03.libero_cases import (CANDIDATES, EVALUATION, VALIDATION, make_case,
                                      physical_hash)
from acaa_goal03.openvla_bridge import TraceEnv, observation_hash
from acaa_goal03.paired_sim import ExclusiveGoal, run_exclusive
from acaa_goal03.initial_relations import require_target_initial
from acaa_goal03.telemetry import ContextTraceEnv, summarize_events

ARMS = ("U", "F", "T", "G", "G+", "C")


def canonical_json_hash(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def state_hash(state):
    return hashlib.sha256(state.tobytes()).hexdigest()


def bddl_paths(registry, directory, task):
    entry = registry["tasks"][str(task)]
    paths = []
    for variant in entry["variants"]:
        name = variant["file"]
        if Path(name).name != name:
            raise ValueError("Nested BDDL path")
        path = Path(directory) / name
        text = path.read_text(encoding="utf-8")
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != variant["sha256_lf"]:
            raise ValueError("BDDL hash mismatch")
        if physical_hash(text) != entry["physical_sha256_lf"]:
            raise ValueError("Physical BDDL hash mismatch")
        paths.append(path)
    if len(paths) != 2 or [v["description"] for v in entry["variants"]] != list(CANDIDATES[task]):
        raise ValueError("Unexpected candidate mapping")
    return paths, [v["predicate"] for v in entry["variants"]]


def snapshot_pair(open_env, paths, predicates, state, cfg, prepare, dummy):
    """Check identical stabilized observations and initially unsatisfied goals."""
    hashes, relation_hashes, relation_audits, first_image = [], [], [], None
    for path in paths:
        env = open_env(path)
        try:
            env.seed(0)
            env.reset()
            obs = env.set_init_state(state)
            monitor = ExclusiveGoal(predicates[0], predicates[1], env.env._eval_predicate)
            if monitor.check() is not None:
                raise ValueError("A goal holds before stabilization")
            for _ in range(cfg.num_steps_wait):
                obs, _, done, _ = env.step(dummy(cfg.model_family))
                if done or monitor.check() is not None:
                    raise ValueError("A goal holds during stabilization")
            relations = require_target_initial(env.env, predicates)
            relation_audits.append(relations)
            relation_hashes.append(canonical_json_hash(relations))
            prepared, _ = prepare(obs)
            hashes.append(observation_hash(prepared))
            if first_image is None:
                first_image = prepared["full_image"].copy()
        finally:
            env.close()
    if len(hashes) != 2 or hashes[0] != hashes[1]:
        raise ValueError("Paired initial policy observations differ")
    if relation_hashes[0] != relation_hashes[1]:
        raise ValueError("Paired initial relation audits differ")
    return {"initial_state_sha256": state_hash(state),
            "initial_observation_sha256": hashes[0],
            "initial_relations_sha256": relation_hashes[0],
            "initial_relation_audit": relation_audits[0]}, first_image


def validate_exclusions(exclusions, layouts):
    """Compare canonical layout and state fingerprints against the supplied exclusion audit."""
    if not exclusions or not set(("stage1", "stage2", "residual", "sealed")).issubset(exclusions.get("scope", [])):
        raise ValueError("A scoped exclusion audit is required")
    for field in ("layout_sha256", "state_sha256"):
        if not isinstance(exclusions.get(field), list):
            raise ValueError("Missing exclusion fingerprints")
        if any(not isinstance(h, str) or len(h) != 64 or
               any(c not in "0123456789abcdef" for c in h) for h in exclusions[field]):
            raise ValueError("Invalid exclusion fingerprint")
    for row in layouts:
        layout = "libero_spatial_t%d_s%d" % (row["task_id"], row["state_id"])
        digest = hashlib.sha256(layout.encode("utf-8")).hexdigest()
        if digest in exclusions["layout_sha256"] or row.get("initial_state_sha256") in exclusions["state_sha256"]:
            raise ValueError("Candidate overlaps an excluded layout or state")


def capture_development(registry, candidate_dir, exclusions, output, get_state, open_env, cfg, prepare, dummy):
    """Capture only the four development layouts. Never opens evaluation candidates."""
    import io
    from PIL import Image
    layouts = [{"task_id": t, "state_id": s} for t, s in VALIDATION]
    validate_exclusions(exclusions, layouts)
    output = Path(output)
    output.mkdir(parents=False, exist_ok=False)
    seen_images = set()
    for row in layouts:
        task, state_id = row["task_id"], row["state_id"]
        state = get_state(task, state_id)
        if state_hash(state) in exclusions["state_sha256"]:
            raise ValueError("Candidate state overlaps an excluded state")
        paths, predicates = bddl_paths(registry, candidate_dir, task)
        snap, image = snapshot_pair(open_env, paths, predicates, state, cfg, prepare, dummy)
        stream = io.BytesIO()
        Image.fromarray(image).save(stream, format="PNG")
        png = stream.getvalue()
        png_hash = hashlib.sha256(png).hexdigest()
        if png_hash in seen_images:
            raise ValueError("Duplicate development image")
        seen_images.add(png_hash)
        name = "libero_spatial_t%d_s%d.png" % (task, state_id)
        with (output / name).open("xb") as f:
            f.write(png)
        row.update(snap, s2_image_sha256=png_hash)
    manifest = {"schema": 1, "status": "development", "split": "validation",
                "registry_sha256": canonical_json_hash(registry),
                "exclusions_sha256": canonical_json_hash(exclusions), "layouts": layouts}
    validate_manifest(manifest, registry, exclusions=exclusions)
    with (output / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    return manifest


def validate_manifest(manifest, registry, evidence=None, exclusions=None):
    if manifest.get("schema") != 1 or manifest.get("registry_sha256") != canonical_json_hash(registry):
        raise ValueError("Manifest schema or registry hash mismatch")
    split, status = manifest.get("split"), manifest.get("status")
    if split == "validation" and status == "development":
        expected = set(VALIDATION)
    elif split == "evaluation_candidate" and status == "locked_evaluation":
        expected = set(EVALUATION)
        if evidence is None or canonical_json_hash(evidence) != manifest.get("feasibility_sha256"):
            raise ValueError("Missing or changed feasibility evidence")
        successes = set()
        for row in evidence.get("episodes", []):
            if row.get("source") == "scripted_expert" and row.get("success") is True:
                successes.add((row["task_id"], row["state_id"], row["variant"],
                               row["initial_state_sha256"], row["initial_observation_sha256"]))
        for row in manifest.get("layouts", []):
            for variant in (0, 1):
                if (row["task_id"], row["state_id"], variant, row.get("initial_state_sha256"),
                    row.get("initial_observation_sha256")) not in successes:
                    raise ValueError("Missing paired scripted-expert feasibility evidence")
    else:
        raise ValueError("Unknown or unapproved manifest status")
    rows = manifest.get("layouts", [])
    if exclusions is None or manifest.get("exclusions_sha256") != canonical_json_hash(exclusions):
        raise ValueError("Missing or changed exclusion audit")
    validate_exclusions(exclusions, rows)
    keys = [(r["task_id"], r["state_id"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Manifest must contain exactly the registered split")
    for row in rows:
        audit = row.get("initial_relation_audit")
        if not isinstance(audit, list) or not audit or canonical_json_hash(audit) != row.get("initial_relations_sha256"):
            raise ValueError("Missing or changed initial relation audit")
        for field in ("initial_state_sha256", "initial_observation_sha256", "s2_image_sha256", "initial_relations_sha256"):
            value = row.get(field, "")
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("Invalid manifest fingerprint: " + field)
    return rows


def generation_index(records, manifest, family, layout, variant, arm):
    matches = [r for r in records if r.get("record_type") == "generation"
               and r.get("case") == f"{family}:{layout}:{variant}" and r.get("arm") == arm]
    if len(matches) != 1:
        raise ValueError("Missing or duplicate real S2 generation")
    row = matches[0]
    if row.get("image_sha256") != manifest["s2_image_sha256"]:
        raise ValueError("S2 image fingerprint mismatch")
    if row.get("status") == "completed" and isinstance(row.get("final_text"), str):
        return row["final_text"]
    return ""


def replay(arm, manifest, registry, candidate_dir, evidence, exclusions, records, get_state,
           open_env, cfg, prepare, infer, process, dummy, max_steps, write):
    if arm not in ARMS:
        raise ValueError("Unknown context arm")
    layouts = validate_manifest(manifest, registry, evidence, exclusions)
    if arm in ("G", "G+"):
        for row in layouts:
            for family in ("C1", "C3", "C5"):
                for variant in (0, 1):
                    layout = "libero_spatial_t%d_s%d" % (row["task_id"], row["state_id"])
                    generation_index(records, row, family, layout, variant, arm)
    for row in layouts:
        task, state_id = row["task_id"], row["state_id"]
        paths, predicates = bddl_paths(registry, candidate_dir, task)
        state = get_state(task, state_id)
        snap, _ = snapshot_pair(open_env, paths, predicates, state, cfg, prepare, dummy)
        for field, value in snap.items():
            if row[field] != value:
                raise ValueError("Stabilized scene differs from manifest: " + field)
        for family in ("C1", "C3", "C5"):
            for variant in (0, 1):
                case = make_case(task, state_id, family, variant)
                text = (generation_index(records, row, family, case.layout, variant, arm)
                        if arm in ("G", "G+") else baseline_text(case, arm))
                result = {"type": "context_episode", "arm": arm, "family": family,
                          "layout": case.layout, "variant": variant, "task_id": task,
                          "state_id": state_id, "text": text, **snap}
                start = time.perf_counter()
                env = None
                traced = None
                try:
                    if not text:
                        result.update(status="completed", success=False, failure="upstream_no_text", steps=0)
                    else:
                        env = open_env(paths[variant])
                        traced = ContextTraceEnv(env, [p[1] for p in predicates], predicates[0][2])
                        outcome = run_exclusive(cfg, traced, state, text, predicates[variant],
                            predicates[1-variant], prepare, infer, process, dummy, max_steps,
                            evaluate=env.env._eval_predicate)
                        first = outcome.get("first_observation_sha256")
                        if first is not None and first != row["initial_observation_sha256"]:
                            raise ValueError("Rollout observation differs from locked snapshot")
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
