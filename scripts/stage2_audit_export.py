"""Audit Stage 2 export integrity and distinguish scores from rollouts."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path


def digest(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def audit(index_path, records_path, traces_path, resources_path):
    index = json.loads(index_path.read_text(encoding="utf-8"))
    with records_path.open("rb") as stream:
        if digest(stream) != index["records_sha256"]:
            raise ValueError("Records checksum mismatch")
    with gzip.open(traces_path, "rb") as stream:
        if digest(stream) != index["traces_sha256"]:
            raise ValueError("Trace checksum mismatch")
    runs = index["runs"]
    hashes = {r["report_sha256"] for r in runs.values()}
    counts, tasks = Counter(), defaultdict(Counter)
    for name, item in runs.items():
        run = item["report"]["run"]
        task = str(run["task"])
        n = item["records"]
        counts["runs"] += 1
        counts["scored_or_physical_records"] += n
        if run.get("source_report_sha256") in hashes:
            kind = "duplicate_source_records"
        elif item["kind"] == "physical_rollouts":
            kind = "physical_choice_rollouts"
        elif run.get("trajectory_reuse"):
            kind = "materialized_assignment_scores"
        elif item["kind"] == "episodes":
            kind = "direct_episode_rollouts"
        else:
            raise ValueError("Unknown run kind: " + name)
        counts[kind] += n
        tasks[task][kind] += n
        counts["trace_records"] += item["trace_records"]
    observed = Counter()
    with records_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            observed[row["run_id"]] += 1
    if set(observed) != set(runs) or any(observed[n] != r["records"] for n, r in runs.items()):
        raise ValueError("Record counts differ from index")
    resources = json.loads(resources_path.read_text(encoding="utf-8"))["records"]
    measured = [r["measurements"] for r in resources]
    return {"scope": "Exported matrix only. Reused scores and duplicate sources are not additional rollouts.",
            "counts": dict(counts), "tasks": {t: dict(c) for t, c in sorted(tasks.items())},
            "resource_attempts": len(measured), "failed_resource_attempts": sum(r["exit_code"] != 0 for r in measured),
            "resource_wall_seconds_sum": sum(r["wall_seconds"] for r in measured),
            "records_sha256": index["records_sha256"], "uncompressed_traces_sha256": index["traces_sha256"]}


def main():
    p = argparse.ArgumentParser()
    for name in ("index", "records", "traces", "resources", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    result = audit(a.index, a.records, a.traces, a.resources)
    with a.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result["counts"]))


if __name__ == "__main__":
    main()
