"""Development-only context capture and replay validation.

The registered development scenes have already been exposed. Their use makes
no independent holdout claim. Locked evaluations still require the separate
complete exclusion provenance and feasibility evidence.
"""
from contextlib import contextmanager
import hashlib
import re

from . import context_runtime as runtime
from .libero_cases import EVALUATION, VALIDATION

HASH = re.compile(r"[0-9a-f]{64}\Z")


def layout_id(task, state):
    return "libero_spatial_t%d_s%d" % (task, state)


def development_exclusions():
    reserved = sorted(hashlib.sha256(layout_id(t, s).encode("utf8")).hexdigest() for t, s in EVALUATION)
    return {"schema": 1, "scope": ["registered_evaluation_layout_ids"],
            "coverage": "registered official layout IDs only",
            "layout_sha256": reserved, "state_sha256": []}


def validate_development_exclusions(exclusions, layouts):
    if exclusions != development_exclusions():
        raise ValueError("Unexpected development exclusion definition")
    allowed = set(VALIDATION)
    keys = [(r.get("task_id"), r.get("state_id")) for r in layouts]
    if not keys or len(keys) != len(set(keys)) or any(k not in allowed for k in keys):
        raise ValueError("Only registered development layouts may be opened")
    for task, state in keys:
        if hashlib.sha256(layout_id(task, state).encode("utf8")).hexdigest() in exclusions["layout_sha256"]:
            raise ValueError("Registered evaluation layout is sealed")


def validate_development_manifest(manifest, registry, evidence=None, exclusions=None):
    if evidence is not None:
        raise ValueError("Development runs do not accept locked feasibility evidence")
    if (manifest.get("schema"), manifest.get("split"), manifest.get("status")) != (1, "validation", "development"):
        raise ValueError("Only the development split is supported")
    if (registry.get("validation_candidates") != [list(x) for x in VALIDATION]
            or registry.get("evaluation_candidates") != [list(x) for x in EVALUATION]):
        raise ValueError("Registry split differs from the registered split")
    if manifest.get("registry_sha256") != runtime.canonical_json_hash(registry):
        raise ValueError("Registry fingerprint mismatch")
    if exclusions != development_exclusions() or manifest.get("exclusions_sha256") != runtime.canonical_json_hash(exclusions):
        raise ValueError("Development exclusion fingerprint mismatch")
    rows = manifest.get("layouts", [])
    validate_development_exclusions(exclusions, rows)
    if {(r["task_id"], r["state_id"]) for r in rows} != set(VALIDATION):
        raise ValueError("Development manifest must cover exactly the registered split")
    for row in rows:
        for field in ("initial_state_sha256", "initial_observation_sha256",
                      "s2_image_sha256", "initial_relations_sha256"):
            if not isinstance(row.get(field), str) or not HASH.fullmatch(row[field]):
                raise ValueError("Invalid development fingerprint: " + field)
        relations = row.get("initial_relation_audit")
        if not isinstance(relations, list) or not relations or runtime.canonical_json_hash(relations) != row["initial_relations_sha256"]:
            raise ValueError("Development relation audit mismatch")
    return rows


@contextmanager
def development_scope():
    """Install development-only validators for one process and restore them."""
    old_exclusions, old_manifest = runtime.validate_exclusions, runtime.validate_manifest
    runtime.validate_exclusions = validate_development_exclusions
    runtime.validate_manifest = validate_development_manifest
    try:
        yield
    finally:
        runtime.validate_exclusions, runtime.validate_manifest = old_exclusions, old_manifest