"""Create public native-run evidence without publishing machine identifiers.

Numeric traces are preserved. Private errors and host metadata are removed.
The original stream stays in the authorized project directory.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

SESSION_FIELDS = frozenset(("type", "arm", "suite", "model_revision", "source",
                            "transformers_source", "libero_source", "unnorm_key"))
EPISODE_FIELDS = frozenset(("type", "arm", "suite", "task_id", "state_id", "text",
    "initial_state_sha256", "status", "success", "first_block", "first_observation_sha256",
    "inference_seconds", "trace", "processor_calls", "seconds"))
PRIVATE_PATTERN = re.compile(
    r"(?i)(/" r"data/|[a-z]:[\\/]users[\\/]|-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"\b(?:gh[pousr]_[a-z0-9]{20,}|hf_[a-z0-9]{20,})|"
    r"(?:api[_-]?key|password|bearer)\s*[:=]\s*\S+)")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def contains_private(value):
    if isinstance(value, str):
        path = re.compile(r"(?i)([a-z]:[\\/]|/(?:data|home|root|mnt|tmp|var)/)")
        return bool(PRIVATE_PATTERN.search(value) or path.search(value))
    if isinstance(value, dict):
        return any(contains_private(k) or contains_private(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return any(contains_private(v) for v in value)
    return False


def sanitize_row(row):
    if not isinstance(row, dict):
        raise ValueError("Expected a JSON object")
    kind = row.get("type")
    if kind == "session":
        unknown = set(row) - SESSION_FIELDS - {"gpu", "storage_preflight"}
        if unknown:
            raise ValueError("Unknown session fields")
        result = {k: row[k] for k in SESSION_FIELDS if k in row}
        gpu, storage = row.get("gpu", {}), row.get("storage_preflight", {})
        result["runtime"] = {"gpu_class": "RTX 4090" if "RTX 4090" in str(gpu.get("name", "")) else "unreported",
                             "budget_ok": storage.get("budget_ok") is True,
                             "shared_reserve_ok": storage.get("shared_reserve_ok") is True}
    elif kind == "episode":
        unknown = set(row) - EPISODE_FIELDS - {"error"}
        if unknown:
            raise ValueError("Unknown episode fields")
        result = {k: row[k] for k in EPISODE_FIELDS if k in row}
        if "error" in row:
            error = str(row["error"])
            name = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)", error)
            result["error_type"] = name.group(1) if name else "unclassified"
            result["error_sha256"] = digest(error.encode("utf8"))
    else:
        raise ValueError("Unknown native record type")
    encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if contains_private(result) or PRIVATE_PATTERN.search(encoded):
        raise ValueError("Potential private material in public evidence")
    return result


def export_bytes(raw):
    rows = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    if not rows or rows[0].get("type") != "session" or sum(r.get("type") == "session" for r in rows) != 1:
        raise ValueError("Expected exactly one leading session")
    clean = [sanitize_row(row) for row in rows]
    data = "".join(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
                   for row in clean).encode("utf8")
    return data, {"scope": "sanitized_native_evidence", "source_sha256": digest(raw),
                  "public_sha256": digest(data), "rows": len(clean),
                  "episodes": sum(row.get("type") == "episode" for row in clean),
                  "redaction": "GPU identifiers, storage details and raw errors withheld"}


def write_export(raw, output, manifest):
    output, manifest = Path(output), Path(manifest)
    if output.resolve() == manifest.resolve() or output.exists() or manifest.exists():
        raise FileExistsError("Export requires two new paths")
    data, metadata = export_bytes(raw)
    with output.open("xb") as f:
        f.write(data)
    with manifest.open("x", encoding="utf8") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)
        f.write("\n")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("manifest")
    args = parser.parse_args()
    print(json.dumps(write_export(Path(args.source).read_bytes(), args.output, args.manifest), sort_keys=True))


if __name__ == "__main__":
    main()