"""Export public, path-free research records from completed runs."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resources(root, name):
    fields = {"gpu", "sample_count", "peak_device_memory_mib", "peak_utilization_pct",
              "peak_power_w", "disk_free_change_bytes", "wall_seconds", "exit_code"}
    result = []
    for path in sorted((root / "logs").glob(name + "_*.resource.json")):
        data = json.loads(path.read_text())
        if set(data) - fields:
            raise ValueError("Unexpected resource fields")
        result.append(data)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, nargs="+", help="label=run-root")
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    index, used = {}, set()
    with (a.output / "records.jsonl").open("x", encoding="utf-8") as stream, (a.output / "traces.jsonl").open("x", encoding="utf-8") as trace_stream:
        for spec in a.source:
            label, root = spec.split("=", 1)
            if not label.replace("_", "").isalnum() or label in used:
                raise ValueError("Invalid or repeated source label")
            used.add(label)
            root = Path(root)
            for path in sorted(root.rglob("report.json")):
                folder = path.parent
                journal = next((folder / n for n in ("episodes.jsonl", "rollouts.jsonl")
                                if (folder / n).exists()), None)
                if not journal:
                    continue
                kind = "episodes" if journal.name == "episodes.jsonl" else "physical_rollouts"
                run_id = label + "/" + folder.relative_to(root).as_posix()
                if run_id in index:
                    raise ValueError("Duplicate run ID")
                report = json.loads(path.read_text())
                if "run" not in report or "seed" not in report:
                    raise ValueError("Incomplete report")
                count = 0
                with journal.open(encoding="utf-8") as source:
                    for line in source:
                        record = json.loads(line)
                        stream.write(json.dumps({"run_id": run_id, "record": record},
                                     separators=(",", ":"), allow_nan=False) + "\n")
                        count += 1
                trace = folder / "traces.jsonl"
                trace_count = 0
                if trace.exists():
                    with trace.open(encoding="utf-8") as source:
                        for line in source:
                            trace_stream.write(json.dumps({"run_id": run_id, "record": json.loads(line)}, separators=(",", ":"), allow_nan=False) + "\n")
                            trace_count += 1
                    if trace_count != count:
                        raise ValueError("Trace count differs from episode count")
                index[run_id] = {"kind": kind, "records": count, "report": report,
                    "trace_records": trace_count, "trace_sha256": digest(trace) if trace.exists() else None,
                    "report_sha256": digest(path), "journal_sha256": digest(journal),
                    "resource_reports": resources(root, folder.name)}
    if not index:
        raise ValueError("No completed runs")
    with (a.output / "index.json").open("x", encoding="utf-8") as stream:
        json.dump({"runs": index, "records_sha256": digest(a.output / "records.jsonl"), "traces_sha256": digest(a.output / "traces.jsonl")},
                  stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("exported", len(index), "runs")


if __name__ == "__main__":
    main()
