"""Run one job on an idle GPU and record private and public resource summaries.

The public summary omits GPU identifiers, PIDs, commands and filesystem paths.
The wrapper never stops other processes.
"""
import argparse
import csv
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def query(fields, kind="gpu", gpu=None):
    command = ["nvidia-smi"]
    if gpu is not None:
        command += ["-i", str(gpu)]
    command += ["--query-" + kind + "=" + fields, "--format=csv,noheader,nounits"]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return [[cell.strip() for cell in row] for row in csv.reader(result.stdout.splitlines()) if row]


def numeric(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def snapshot(gpu):
    rows = query("uuid,name,memory.used,utilization.gpu,power.draw", gpu=gpu)
    if len(rows) != 1:
        raise RuntimeError("Expected one selected GPU")
    uuid, name, memory, utilization, power = rows[0]
    apps = [dict(pid=r[1], memory_mib=numeric(r[2])) for r in
            query("gpu_uuid,pid,used_memory", kind="compute-apps") if len(r) == 3 and r[0] == uuid]
    return {"time": now(), "uuid": uuid, "name": name, "memory_mib": numeric(memory),
            "utilization_pct": numeric(utilization), "power_w": numeric(power), "compute_apps": apps}


def summarize(samples, elapsed, code, before, after):
    def peak(field):
        values = [s[field] for s in samples if s[field] is not None]
        return max(values) if values else None
    return {"gpu": samples[0]["name"], "sample_count": len(samples),
            "peak_device_memory_mib": peak("memory_mib"), "peak_utilization_pct": peak("utilization_pct"),
            "peak_power_w": peak("power_w"), "disk_free_change_bytes": after - before,
            "wall_seconds": elapsed, "exit_code": code}


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--public-report", type=Path)
    parser.add_argument("--interval", type=float, default=5)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or args.interval <= 0 or args.record.exists() or (args.public_report and args.public_report.exists()):
        parser.error("A command, positive interval and new report paths are required")
    pmon = subprocess.run(["nvidia-smi", "pmon", "-i", str(args.gpu), "-c", "1"],
                          check=True, capture_output=True, text=True).stdout
    initial = snapshot(args.gpu)
    if initial["compute_apps"] or (initial["utilization_pct"] or 0) > 5 or (initial["memory_mib"] or 0) > 256:
        raise RuntimeError("Selected GPU has an active workload")
    before = shutil.disk_usage(args.project_root).free
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    started = time.perf_counter()
    proc = subprocess.Popen(command, env=env)
    samples = [initial]
    try:
        while proc.poll() is None:
            time.sleep(args.interval)
            samples.append(snapshot(args.gpu))
        code = proc.wait()
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
    elapsed = time.perf_counter() - started
    after = shutil.disk_usage(args.project_root).free
    samples.append(snapshot(args.gpu))
    private = {"started": initial["time"], "pmon_before": pmon, "command": command, "samples": samples,
               "disk_free_bytes_before": before, "disk_free_bytes_after": after,
               "wall_seconds": elapsed, "exit_code": code}
    write_new(args.record, private)
    if args.public_report:
        write_new(args.public_report, summarize(samples, elapsed, code, before, after))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
