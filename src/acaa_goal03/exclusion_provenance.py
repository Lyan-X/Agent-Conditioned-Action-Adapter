"""Verify the provenance of exclusion metadata before a locked evaluation.

This checks file integrity and declared coverage. It cannot establish that a
human's mapping is correct or that two differently identified scenes are
physically independent. Keep the evidence bundle private when appropriate.
"""
import hashlib
import json
from pathlib import Path
import re

SCOPES = frozenset(("stage1", "stage2", "residual", "sealed"))
SCHEME = "namespaced_layout_id_and_sim_state_bytes_v1"
LAYOUT = re.compile(r"libero_spatial_t(?:[0-9])_s(?:0|[1-9][0-9]*)")
HEX = re.compile(r"[0-9a-f]{64}")


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def valid_hash(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def contained_file(root, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("Evidence paths must be relative and contained")
    path = (root / name).resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError("Evidence file is missing or outside the bundle")
    return path


def read_object(path):
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def checked_reference(root, ref):
    if not isinstance(ref, dict) or not valid_hash(ref.get("sha256")):
        raise ValueError("Evidence reference needs a SHA-256")
    path = contained_file(root, ref.get("path"))
    if digest_file(path) != ref["sha256"]:
        raise ValueError("Evidence file hash mismatch")
    return path


def verify_bundle(bundle_path, exclusions, layouts):
    """Validate source ledgers and their exact union against the exclusion list."""
    bundle_path = Path(bundle_path).resolve()
    root = bundle_path.parent
    bundle = read_object(bundle_path)
    if bundle.get("schema") != 1 or bundle.get("identity_scheme") != SCHEME:
        raise ValueError("Unsupported exclusion provenance schema or identity scheme")
    sources = bundle.get("sources")
    if not isinstance(sources, dict) or set(sources) != SCOPES:
        raise ValueError("Evidence must cover stage1, stage2, residual and sealed")
    layout_hashes, state_hashes = set(), set()
    ledger_paths = set()
    for scope in sorted(SCOPES):
        ledger_path = checked_reference(root, sources[scope])
        if ledger_path in ledger_paths or ledger_path == bundle_path:
            raise ValueError("Each scope needs a distinct ledger")
        ledger_paths.add(ledger_path)
        ledger = read_object(ledger_path)
        if (ledger.get("schema") != 1 or ledger.get("scope") != scope or
                ledger.get("identity_scheme") != SCHEME or ledger.get("complete") is not True):
            raise ValueError("Incomplete or mismatched exclusion ledger")
        notes = ledger.get("mapping_notes")
        if not isinstance(notes, str) or not notes.strip():
            raise ValueError("Ledger must explain coverage and identity mapping")
        artifacts = ledger.get("source_artifacts")
        if not isinstance(artifacts, list) or not artifacts:
            raise ValueError("Ledger must reference source metadata")
        for artifact in artifacts:
            source_path = checked_reference(root, artifact)
            if source_path in (bundle_path, ledger_path):
                raise ValueError("Ledger cannot cite itself as source metadata")
        records = ledger.get("records")
        if not isinstance(records, list) or not records:
            raise ValueError("An empty ledger cannot establish coverage")
        seen = set()
        for record in records:
            if not isinstance(record, dict):
                raise ValueError("Invalid ledger record")
            layout_id, state = record.get("layout_id"), record.get("state_sha256")
            if (not isinstance(layout_id, str) or
                    not (LAYOUT.fullmatch(layout_id) or re.fullmatch(
                        re.escape(scope) + r":[A-Za-z0-9][A-Za-z0-9_.-]*", layout_id)) or
                    not valid_hash(state)):
                raise ValueError("Each record needs a mapped layout ID and state fingerprint")
            if layout_id in seen:
                raise ValueError("Duplicate layout in a scope")
            seen.add(layout_id)
            layout_hashes.add(hashlib.sha256(layout_id.encode("utf-8")).hexdigest())
            state_hashes.add(state)
    if not isinstance(exclusions, dict) or set(exclusions.get("scope", [])) != SCOPES:
        raise ValueError("Exclusion scope does not match provenance")
    for key, expected in (("layout_sha256", layout_hashes), ("state_sha256", state_hashes)):
        values = exclusions.get(key)
        if (not isinstance(values, list) or not all(valid_hash(v) for v in values) or
                len(values) != len(set(values)) or set(values) != expected):
            raise ValueError("Exclusion fingerprints do not match source ledgers")
    if not isinstance(layouts, list) or not layouts:
        raise ValueError("Locked evaluation requires fingerprinted layouts")
    for row in layouts:
        if not isinstance(row, dict):
            raise ValueError("Invalid evaluation layout")
        task, state_id = row.get("task_id"), row.get("state_id")
        state = row.get("initial_state_sha256")
        if (type(task) is not int or not 0 <= task <= 9 or type(state_id) is not int or
                state_id < 0 or not valid_hash(state)):
            raise ValueError("Evaluation layout needs a canonical ID and state fingerprint")
        layout = "libero_spatial_t%d_s%d" % (task, state_id)
        if (hashlib.sha256(layout.encode("utf-8")).hexdigest() in layout_hashes or
                state in state_hashes):
            raise ValueError("Evaluation overlaps an excluded layout or state")
    return {"scopes": sorted(SCOPES), "layout_count": len(layout_hashes),
            "state_count": len(state_hashes), "bundle_sha256": digest_file(bundle_path)}
