"""Sanitize and audit timing and drawer pilot evidence without machine metadata."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import statistics

from .context_evidence import sanitize_context_row
from .native_evidence import contains_private

TIMING_FIELDS = frozenset(("type", "layout", "family", "variant", "prompt", "generation",
    "s2_wall_seconds", "s1_first_call_seconds", "first_action_seconds", "pipeline_seconds",
    "prior_text_matches", "success", "failure"))
DRAWER_FIELDS = frozenset(("type", "variant", "arm", "text", "tool_trace", "status", "success",
    "failure", "steps", "first_block", "first_observation_sha256", "model_seconds", "seconds",
    "trace", "error_type"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sanitize_extra(row, kind):
    if kind == "timing" and row.get("type") == "session":
        if set(row) != {"type", "worker", "schedule", "scope"}:
            raise ValueError("Unexpected timing session")
        if set(row["worker"]) != {"event", "placement", "gpu_limit_bytes", "cpu_limit_bytes", "dtype"}:
            raise ValueError("Unexpected worker metadata")
        result = dict(row)
    elif kind == "timing" and row.get("type") == "timing":
        if set(row) != TIMING_FIELDS:
            raise ValueError("Unexpected timing fields")
        result = dict(row)
        generation = dict(row["generation"])
        had_type = "record_type" in generation
        generation["record_type"] = "generation"
        generation = sanitize_context_row(generation, "s2")
        if not had_type:
            generation.pop("record_type")
        result["generation"] = generation
    elif kind == "drawer" and row.get("type") == "drawer_episode":
        if set(row) - DRAWER_FIELDS:
            raise ValueError("Unexpected drawer fields")
        result = dict(row)
        trace = []
        for step in row.get("trace", []):
            if set(step) - {"action", "eef_position", "done"}:
                raise ValueError("Unexpected drawer trace")
            trace.append(dict(step))
        result["trace"] = trace
    else:
        raise ValueError("Unexpected supplemental record")
    if contains_private(result):
        raise ValueError("Potential private material")
    json.dumps(result, allow_nan=False)
    return result


def write_extra(raw, kind, output, manifest):
    output, manifest = Path(output), Path(manifest)
    if output.exists() or manifest.exists() or output.resolve() == manifest.resolve():
        raise FileExistsError("Export requires new paths")
    rows = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    clean = [sanitize_extra(row, kind) for row in rows]
    if not clean:
        raise ValueError("Empty evidence")
    data = "".join(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
                   for row in clean).encode("utf8")
    packed = gzip.compress(data, mtime=0)
    meta = {"scope": kind, "source_sha256": sha(raw), "public_jsonl_sha256": sha(data),
            "gzip_sha256": sha(packed), "rows": len(clean),
            "redaction": "Machine identifiers and private paths excluded"}
    with output.open("xb") as f:
        f.write(packed)
    with manifest.open("x", encoding="utf8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
        f.write("\n")
    return meta


def read_extra(directory, stem, kind):
    base = Path(directory) / "runs" / stem
    packed = base.with_suffix(".jsonl.gz").read_bytes()
    meta = json.loads(base.with_suffix(".manifest.json").read_text(encoding="utf8"))
    raw = gzip.decompress(packed)
    rows = [json.loads(line) for line in raw.decode("utf8").splitlines() if line.strip()]
    if (sha(packed) != meta["gzip_sha256"] or sha(raw) != meta["public_jsonl_sha256"]
            or len(rows) != meta["rows"] or meta["scope"] != kind):
        raise ValueError("Supplemental checksum mismatch")
    return [sanitize_extra(row, kind) for row in rows], meta


def median(values):
    clean = [x for x in values if x is not None]
    return statistics.median(clean) if clean else None


def analyze_timing(directory):
    rows, meta = read_extra(directory, "DEVELOPMENT_001_TIMING", "timing")
    if rows[0]["type"] != "session" or any(r["type"] != "timing" for r in rows[1:]):
        raise ValueError("Invalid timing stream")
    seen = {(r["family"], r["prompt"]) for r in rows[1:]}
    if seen != {(f, p) for f in ("C1", "C3", "C5") for p in ("G", "G+")} or len(rows) != 7:
        raise ValueError("Incomplete timing pilot")
    groups = {}
    for prompt in ("G", "G+"):
        selected = [r for r in rows[1:] if r["prompt"] == prompt]
        groups[prompt] = {"attempts": len(selected), "successes": sum(r["success"] for r in selected),
            "prior_text_matches": sum(r["prior_text_matches"] for r in selected),
            **{k: median([r[k] for r in selected]) for k in
               ("s2_wall_seconds", "s1_first_call_seconds", "first_action_seconds", "pipeline_seconds")}}
    return {"scope": "Three development contexts per prompt, S2 CPU offload and one shared GPU",
            "source_sha256": meta["source_sha256"], "worker": rows[0]["worker"],
            "groups": groups, "records": rows[1:],
            "limits": ["Models preloaded, initial observation capture and model loading excluded.",
                "First action includes S2 generation, environment reset and stabilization, and first S1 call.",
                "Pipeline includes the full simulated episode and instrumentation.",
                "One trial per context and prompt cannot establish a stable latency estimate."]}


def analyze_drawer(directory):
    rows, meta = read_extra(directory, "openvla_drawer_context_001", "drawer")
    expected = {(v, a) for v in (0, 1) for a in ("U", "F", "C1", "C3", "C5")}
    if len(rows) != len(expected) or {(r["variant"], r["arm"]) for r in rows} != expected:
        raise ValueError("Incomplete drawer pilot")
    observations = {r.get("first_observation_sha256") for r in rows if r.get("first_observation_sha256")}
    if len(observations) != 1:
        raise ValueError("Drawer observations differ")
    groups = {}
    for arm in ("U", "F", "C1", "C3", "C5"):
        selected = [r for r in rows if r["arm"] == arm]
        groups[arm] = {"attempts": len(selected), "successes": sum(r["success"] is True for r in selected),
            "paired_success": all(r["success"] is True and r["status"] == "completed" for r in selected),
            "failures": dict(Counter(r.get("failure") or r.get("error_type") or "none" for r in selected)),
            "variants": [{"variant": r["variant"], "text": r["text"], "success": r["success"],
                          "failure": r.get("failure"), "status": r["status"]} for r in selected]}
    return {"scope": "One official drawer scene and two goals; deterministic context text, no S2 generation",
            "source_sha256": meta["source_sha256"], "groups": groups,
            "limits": ["This is a pilot on one layout, not independent cross-skill generalization.",
                "C1/C3/C5 are supplied context text and do not establish Agent tool use."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("kind", choices=("timing", "drawer"))
    parser.add_argument("output")
    args = parser.parse_args()
    result = analyze_timing(args.directory) if args.kind == "timing" else analyze_drawer(args.directory)
    with Path(args.output).open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(json.dumps(result["groups"], sort_keys=True))


if __name__ == "__main__":
    main()
