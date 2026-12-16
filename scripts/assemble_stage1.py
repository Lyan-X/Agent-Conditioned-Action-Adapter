"""Collect an explicitly sanitized Stage 1 candidate from completed runs.

No raw logs, model weights, images or simulator assets are copied. The caller
must review the resulting candidate before any public Git commit.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import numpy as np

from merge_diagnostics import merge
from run_stage1 import jobs
from summarize_results import compare, nuisance_change, summarize


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def public_report(report, video_group):
    fields = ("arm", "split", "swap_context", "checkpoint_sha256", "max_steps",
              "replan_steps", "release_guard", "stable_checks", "diagnostic_version", "source_sha256_normalized_utf8", "diagnostic_source_sha256_normalized_utf8")
    output = {k: report.get(k) for k in fields}
    episodes = []
    for ep in report["episodes"]:
        kept = {k: ep[k] for k in ("key", "initial", "family", "steps", "outcome", "wrong_target",
                                  "wall_seconds", "first_action", "lift_diagnostics") if k in ep}
        times = ep["policy_latency_seconds"]
        kept["policy_latency"] = {"n": len(times), "p50": float(np.percentile(times, 50)),
                                  "p95": float(np.percentile(times, 95))}
        kept["video"] = video_group + "/" + ep["key"] + ".mp4" if ep.get("video") else None
        episodes.append(kept)
    output["episodes"] = episodes
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--primary", type=Path, required=True)
    p.add_argument("--supplement", type=Path, required=True)
    p.add_argument("--task0-contexts", type=Path, required=True)
    p.add_argument("--task1-contexts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    runs = args.output / "runs"
    runs.mkdir()
    contexts = [read(x / "manifest.json")["records"] for x in
                (args.task0_contexts, args.task1_contexts)]
    contexts = [{r["key"]: r for r in rows} for rows in contexts]
    reports = [{}, {}]
    resources = {}
    video_count = 0
    video_traces = {"0": {}, "1": {}}
    for label, task, arm, variant, guard in jobs():
        path = args.primary / label / "report.json"
        report = read(path)
        if report.get("diagnostic_version") != "lift-proxy-v1":
            report = merge(report, read(args.supplement / ("G18_" + label) / "report.json"))
        if label.startswith("G14_"):
            key = arm
        elif label.endswith("_swap"):
            key = arm + "_swap"
        elif variant == "nuisance":
            key = "nuisance"
        elif arm == "latent_last":
            key = "latent_last"
        else:
            key = "latent_noguard"
        reports[task][key] = report
        public = public_report(report, label)
        write(runs / ("STAGE1_" + label + "_rollouts.json"), public)
        for ep in report["episodes"]:
            if not ep.get("video"):
                continue
            source = path.parent / ep["video"]
            destination = args.output / "videos" / label / (ep["key"] + ".mp4")
            if not source.is_file() or source.suffix != ".mp4":
                raise ValueError("Missing recorded video")
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            if ep["key"] not in video_traces[str(task)]:
                row = contexts[task][ep["key"]]
                call = re.search(r"<tool_call>.*?</tool_call>", row["generated_reply"], re.S)
                if not call or row["family"] != "tool":
                    raise ValueError("Missing recorded tool call for video")
                video_traces[str(task)][ep["key"]] = {
                    "tool": row["tool"], "arguments": row["arguments"], "result": row["result"],
                    "generated_call": call.group(0), "input_sha256": row["input_sha256"]}
            video_count += 1
        resources[label] = read(args.primary / (label + ".resources.json"))
    write(runs / "STAGE1_video_tool_traces.json", {"tasks": video_traces})
    if video_count != 16:
        raise ValueError("Expected 16 prespecified simulator recordings, found " + str(video_count))
    for task in (0, 1):
        generated = read(args.supplement / ("G" + str(19 + task) + "_generated_contexts") / "manifest.json")
        generated_context = {r["key"]: r for r in generated["records"]}
        report = read(args.supplement / ("G23_t" + str(task) + "_generated") / "report.json")
        reports[task]["generated"] = report
        write(runs / ("STAGE1_G23_t" + str(task) + "_rollouts.json"), public_report(report, ""))
        selected = {}
        for name, value in reports[task].items():
            source = generated_context if name == "generated" else contexts[task]
            selected[name] = summarize(value, source, name != "nuisance")
        comparisons = {name: compare(reports[task]["latent"], value)
                       for name, value in reports[task].items() if name != "latent"}
        result = {"summaries": selected, "latent_minus": comparisons,
                  "uncertainty": "2000 paired scene bootstrap resamples within family, seed 7",
                  "nuisance_first_action_change": nuisance_change(reports[task]["latent"], reports[task]["nuisance"])
                      if "nuisance" in reports[task] else None,
                  "latency_note": "Staged estimates sum separately measured stages. See G22 for live timings."}
        write(runs / ("STAGE1_task" + str(task) + "_summary.json"), result)
        for prefix in ("G17", "G24"):
            name = prefix + "_t" + str(task)
            write(runs / (name + "_offline.json"), read(args.supplement / (name + "_offline.json")))
        subprocess.run([sys.executable, str(Path(__file__).with_name("summarize_subgoals.py")),
            "--contexts", str(args.supplement / ("G" + str(19 + task) + "_generated_contexts")),
            "--output", str(runs / ("G" + str(19 + task) + "_subgoal_summary.json"))], check=True)
    write(runs / "G21_generated_training.json",
          read(args.supplement / "G21_generated_training" / "report.json"))
    write(runs / "G22_live_interfaces.json", read(args.supplement / "G22_live_interfaces" / "report.json"))
    for path in sorted(args.supplement.glob("*.resources.json")):
        resources[path.name.removesuffix(".resources.json")] = read(path)
    write(runs / "STAGE1_resources.json", resources)
    print("Candidate collected with", video_count, "prespecified recordings")


if __name__ == "__main__":
    main()
