"""Export and audit standard-task S2-to-OpenVLA evidence."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import statistics

from . import fast_rua, openvla_bridge
from .context_evidence import sanitize_context_row, private_error
from .context_runtime import canonical_json_hash
from .native_evidence import contains_private
from .standard_language import validate_capture
from .standard_replay import generation_text
from .standard_language_normalization import normalize


def sha(data):
    return hashlib.sha256(data).hexdigest()


def runtime_metadata(row):
    gpu, storage = row.get("gpu", {}), row.get("storage_preflight", {})
    return {"gpu_class": "RTX 4090" if "RTX 4090" in str(gpu.get("name", "")) else "unreported",
            "budget_ok": storage.get("budget_ok") is True,
            "shared_reserve_ok": storage.get("shared_reserve_ok") is True}


def sanitize(row, kind):
    if kind == "s2" and row.get("record_type") == "session":
        allowed = {"record_type", "scope", "model_revision", "model_sha256", "capture_sha256",
                   "dtype", "decoding", "guided", "strong_prompt", "submission_tool", "load_seconds",
                   "gpu", "storage_preflight"}
        if set(row) - allowed:
            raise ValueError("Unknown standard S2 session fields")
        clean = {k: v for k, v in row.items() if k not in ("gpu", "storage_preflight")}
        clean["runtime"] = runtime_metadata(row)
    elif kind == "s2" and row.get("record_type") == "generation":
        extra = {"task_id", "state_id", "capture_sha256", "initial_state_sha256"}
        clean = sanitize_context_row({k: v for k, v in row.items() if k not in extra}, "s2")
        clean.update({k: row[k] for k in extra if k in row})
    elif kind == "s1" and row.get("type") == "session":
        allowed = {"type", "arm", "model_revision", "source", "unnorm_key", "capture_sha256",
                   "gpu", "storage_preflight"}
        if set(row) - allowed:
            raise ValueError("Unknown standard S1 session fields")
        clean = {k: v for k, v in row.items() if k not in ("gpu", "storage_preflight")}
        clean["runtime"] = runtime_metadata(row)
    elif kind == "s1" and row.get("type") == "episode":
        allowed = {"type", "arm", "suite", "task_id", "state_id", "text", "initial_state_sha256",
                   "s2_status", "status", "success", "first_block", "first_observation_sha256",
                   "inference_seconds", "seconds", "trace", "processor_calls", "error"}
        if set(row) - allowed:
            raise ValueError("Unknown standard S1 episode fields")
        clean = {k: v for k, v in row.items() if k != "error"}
        if "error" in row:
            clean.update(private_error(row["error"]))
    else:
        raise ValueError("Unexpected standard evidence")
    if contains_private(clean):
        raise ValueError("Private content in standard evidence")
    json.dumps(clean, allow_nan=False)
    return clean


def export(raw, kind, output, manifest):
    output, manifest = Path(output), Path(manifest)
    if output.exists() or manifest.exists() or output.resolve() == manifest.resolve():
        raise FileExistsError("New paths required")
    rows = [json.loads(s) for s in raw.decode("utf-8-sig").splitlines() if s.strip()]
    if len(rows) != 21:
        raise ValueError("Expected one session and 20 episodes")
    clean = [sanitize(r, kind) for r in rows]
    data = "".join(json.dumps(r, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
                   for r in clean).encode("utf8")
    packed = gzip.compress(data, mtime=0)
    meta = {"scope": "standard_" + kind, "source_sha256": sha(raw), "public_jsonl_sha256": sha(data),
            "gzip_sha256": sha(packed), "rows": len(clean), "redaction": "Machine and storage metadata removed"}
    with output.open("xb") as f:
        f.write(packed)
    with manifest.open("x", encoding="utf8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
        f.write("\n")
    return meta


def read(directory, stem, kind):
    base = Path(directory) / "runs" / stem
    packed = base.with_suffix(".jsonl.gz").read_bytes()
    meta = json.loads(base.with_suffix(".manifest.json").read_text(encoding="utf8"))
    raw = gzip.decompress(packed)
    rows = [json.loads(s) for s in raw.decode("utf8").splitlines() if s.strip()]
    if (sha(packed) != meta["gzip_sha256"] or sha(raw) != meta["public_jsonl_sha256"]
            or len(rows) != meta["rows"] or meta["scope"] != "standard_" + kind or contains_private(rows)):
        raise ValueError("Standard evidence checksum mismatch")
    return rows, meta


def analyze(directory, normalized=False):
    directory = Path(directory)
    capture = json.loads((directory / "STANDARD_001_CAPTURE.json").read_text(encoding="utf8"))
    frames = validate_capture(capture)
    s2, m2 = read(directory, "standard_001_S2", "s2")
    s1, m1 = read(directory, "standard_001_S1N" if normalized else "standard_001_S1", "s1")
    if (s2[0].get("model_revision") != fast_rua.MODEL_REVISION
            or s2[0].get("model_sha256") != fast_rua.MODEL_SHA256
            or s2[0].get("capture_sha256") != canonical_json_hash(capture)
            or s1[0].get("capture_sha256") != canonical_json_hash(capture)
            or s1[0].get("model_revision") is None or s1[0].get("source") != openvla_bridge.OFT_COMMIT):
        raise ValueError("Standard session identity mismatch")
    gen = {(r["task_id"], r["state_id"]): r for r in s2[1:]}
    episodes = {(r["task_id"], r["state_id"]): r for r in s1[1:]}
    if len(s2) != 21 or len(s1) != 21 or gen.keys() != frames.keys() or episodes.keys() != frames.keys():
        raise ValueError("Incomplete standard schedule")
    counts, records = Counter(), []
    for key, frame in sorted(frames.items()):
        g, e = gen[key], episodes[key]
        expected = generation_text(g)
        if normalized and expected:
            expected = normalize(expected)
        if (g.get("image_sha256") != frame["image_sha256"] or
                g.get("initial_state_sha256") != frame["initial_state_sha256"] or
                e.get("initial_state_sha256") != frame["initial_state_sha256"] or
                e.get("text") != expected or e.get("s2_status") != g.get("status")):
            raise ValueError("Standard input mismatch")
        success = e.get("status") == "completed" and e.get("success") is True
        counts["attempts"] += 1
        counts["success"] += success
        counts["s1_status_" + e["status"]] += 1
        counts["s2_status_" + g["status"]] += 1
        counts["processor_calls"] += len(e.get("processor_calls") or [])
        counts["token_mismatches"] += sum(r.get("matches_untruncated_text") is not True for r in e.get("processor_calls") or [])
        record = {"task": key[0], "state": key[1], "official_text": frame["instruction"],
                  "generated_text": g.get("final_text"), "status": e.get("status"), "success": success}
        if normalized:
            record["policy_text"] = e.get("text")
        records.append(record)
    return {"scope": ("Ten official Spatial tasks, post-hoc normalized G+ language" if normalized else
                      "Ten official Spatial tasks, two states each, G+ language only"),
            "capture_sha256": canonical_json_hash(capture), "s2_source_sha256": m2["source_sha256"],
            "s1_source_sha256": m1["source_sha256"], "counts": dict(counts), "records": records,
            "median_s1_seconds": statistics.median(r["seconds"] for r in s1[1:]),
            "limits": ["S1 episode time excludes S2 and model loading.",
                       "The standard task instruction already specifies the goal.",
                       "Two states share each task description."]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory")
    p.add_argument("output")
    p.add_argument("--normalized", action="store_true")
    a = p.parse_args()
    result = analyze(a.directory, a.normalized)
    with Path(a.output).open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(result["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
