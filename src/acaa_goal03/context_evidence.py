"""Export development evidence with machine metadata removed."""
import gzip
import json
from pathlib import Path
import re

from .native_evidence import contains_private, digest, sanitize_row

S2_SESSION = frozenset(("record_type", "model_revision", "model_sha256", "dtype", "decoding",
    "tool_scaffold", "submission_tool", "manifest_sha256", "load_seconds"))
S2_GENERATION = frozenset(("record_type", "case", "family", "layout", "variant", "arm", "status",
    "final_text", "generated", "tools", "semantic_screen", "model_seconds", "tool_seconds", "image_sha256"))
S1_EPISODE = frozenset(("type", "arm", "family", "layout", "variant", "task_id", "state_id", "text",
    "initial_state_sha256", "initial_observation_sha256", "initial_relations_sha256", "initial_relation_audit",
    "success", "failure", "steps", "first_block", "first_observation_sha256", "model_seconds",
    "status", "seconds", "trace", "events", "processor_calls"))


def private_error(value):
    text = str(value)
    name = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)", text)
    return {"error_type": name.group(1) if name else "unclassified", "error_sha256": digest(text.encode("utf8"))}


def sanitize_context_row(row, kind):
    if not isinstance(row, dict):
        raise ValueError("Expected record object")
    if kind == "s1" and row.get("type") == "session":
        return sanitize_row(row)
    if kind == "s2" and row.get("record_type") == "session":
        if set(row) - S2_SESSION - {"gpu", "storage_preflight"}:
            raise ValueError("Unknown S2 session fields")
        result = {k: row[k] for k in S2_SESSION if k in row}
        gpu, storage = row.get("gpu", {}), row.get("storage_preflight", {})
        result["runtime"] = {"gpu_class": "RTX 4090" if "RTX 4090" in str(gpu.get("name", "")) else "unreported",
                             "budget_ok": storage.get("budget_ok") is True,
                             "shared_reserve_ok": storage.get("shared_reserve_ok") is True}
    elif kind == "s2" and row.get("record_type") == "generation":
        if set(row) - S2_GENERATION:
            raise ValueError("Unknown S2 generation fields")
        result = dict(row)
    elif kind == "s1" and row.get("type") == "context_episode":
        if set(row) - S1_EPISODE - {"error"}:
            raise ValueError("Unknown S1 episode fields")
        result = {k: row[k] for k in S1_EPISODE if k in row}
        if "error" in row:
            result.update(private_error(row["error"]))
        if "trace" in result:
            trace = []
            for step in result["trace"]:
                item = dict(step)
                if "telemetry_error" in item:
                    item["telemetry_error_redacted"] = private_error(item.pop("telemetry_error"))
                trace.append(item)
            result["trace"] = trace
    else:
        raise ValueError("Unexpected development record")
    if contains_private(result):
        raise ValueError("Potential private material in development evidence")
    json.dumps(result, allow_nan=False)
    return result


def export_context(raw, kind):
    if kind not in ("s1", "s2"):
        raise ValueError("Unknown evidence kind")
    rows = [json.loads(s) for s in raw.decode("utf-8-sig").splitlines() if s.strip()]
    if not rows:
        raise ValueError("Empty stream")
    session_key = "type" if kind == "s1" else "record_type"
    if rows[0].get(session_key) != "session" or sum(r.get(session_key) == "session" for r in rows) != 1:
        raise ValueError("Expected one leading session")
    clean = [sanitize_context_row(r, kind) for r in rows]
    data = "".join(json.dumps(r, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
                   for r in clean).encode("utf8")
    compressed = gzip.compress(data, mtime=0)
    return compressed, {"scope": "development_" + kind, "source_sha256": digest(raw),
        "public_jsonl_sha256": digest(data), "gzip_sha256": digest(compressed), "rows": len(clean),
        "redaction": "Machine identifiers, storage details and raw exception text withheld"}


def write_context(raw, kind, output, manifest):
    output, manifest = Path(output), Path(manifest)
    if output.resolve() == manifest.resolve() or output.exists() or manifest.exists():
        raise FileExistsError("Export requires new paths")
    data, metadata = export_context(raw, kind)
    with output.open("xb") as f:
        f.write(data)
    with manifest.open("x", encoding="utf8") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)
        f.write("\n")
    return metadata


def read_context(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return [json.loads(s) for s in f if s.strip()]