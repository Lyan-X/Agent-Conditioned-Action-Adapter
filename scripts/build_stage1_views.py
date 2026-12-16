"""Build reproducible Stage 1 tables, plots, dashboard and LaTeX results.

Inputs are the sanitized public files produced by assemble_stage1.py.
"""
import argparse
import csv
import html
import json
import math
from build_training_plot import load_arms, training_svg
from pathlib import Path

METHODS = ("current", "subgoal", "generated", "text", "structured", "latent", "latent_last")
LIVE = METHODS[:-1]
NAMES = {"current": "Current only", "subgoal": "Rendered subgoal", "generated": "Generated subgoal",
         "text": "Full text", "structured": "Structured", "latent": "Latent, four layers",
         "latent_last": "Latent, last layer", "latent_swap": "Latent, swapped",
         "text_swap": "Text, swapped", "structured_swap": "Structured, swapped",
         "nuisance": "Latent, nuisance", "latent_noguard": "Latent, no guard"}
FAMILIES = ("tool", "history")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def percent(value):
    return f"{value * 100:.1f}%"


def pair(entry):
    return f'{entry["both_success"]}/{entry["pairs"]}'


def svg_start(width, height, title, description):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{html.escape(title)}</title><desc id="desc">{html.escape(description)}</desc>',
            '<rect width="100%" height="100%" fill="#fff"/>',
            '<g font-family="Arial, sans-serif" fill="#203044">']


def label(x, y, value, size=13, extra=""):
    return f'<text x="{x}" y="{y}" font-size="{size}" {extra}>{html.escape(str(value))}</text>'


def success_svg(tasks):
    parts = svg_start(1060, 700, "Paired placement success",
        "Each panel shows the fraction of scene pairs in which both assignments succeeded.")
    parts += [label(24, 35, "Both assignments successful", 23, 'font-weight="bold"'),
              label(24, 57, "Scene pairs, stable ten-check criterion", 13)]
    for index, (task, family) in enumerate((t, f) for t in (0, 1) for f in FAMILIES):
        x, y = 20 + (index % 2) * 520, 78 + (index // 2) * 308
        parts += [f'<rect x="{x}" y="{y}" width="500" height="292" rx="9" fill="#f4f7fa"/>',
                  label(x + 13, y + 25, f"Task {task} · {family}", 17, 'font-weight="bold"')]
        for j, method in enumerate(METHODS):
            entry = tasks[task]["summaries"][method][family]
            by = y + 42 + j * 31
            parts += [label(x + 13, by + 15, NAMES[method], 12),
                      f'<rect x="{x + 154}" y="{by}" width="270" height="19" rx="3" fill="#dce4ed"/>',
                      f'<rect x="{x + 154}" y="{by}" width="{270 * entry["pair_success"]:.2f}" height="19" rx="3" fill="{"#087f8c" if method == "latent" else "#597fa6"}"/>',
                      label(x + 431, by + 15, pair(entry), 12)]
    parts.append('</g></svg>')
    return "\n".join(parts) + "\n"


def latency_svg(timing):
    values = timing["summary"]
    maximum = max(values[m]["observation_to_action_seconds"]["p95"] for m in LIVE)
    maximum = max(0.1, math.ceil(maximum * 2) / 2)
    parts = svg_start(900, 330, "Live observation-to-action latency",
        "Bars show median latency. Lines show the 95th percentile for each interface.")
    parts += [label(20, 30, "Live observation to action", 22, 'font-weight="bold"'),
              label(20, 51, "Median bar and p95 marker, seconds", 13)]
    for i, method in enumerate(LIVE):
        entry = values[method]["observation_to_action_seconds"]
        y = 72 + 39 * i
        scale = 580 / maximum
        parts += [label(20, y + 17, NAMES[method]),
                  f'<rect x="184" y="{y}" width="580" height="23" rx="3" fill="#e5ebf1"/>',
                  f'<rect x="184" y="{y}" width="{entry["p50"] * scale:.2f}" height="23" rx="3" fill="#087f8c"/>',
                  f'<path d="M {184 + entry["p95"] * scale:.2f} {y - 3} v 29" stroke="#a53b28" stroke-width="3"/>',
                  label(775, y + 17, f'{entry["p50"]:.3f} / {entry["p95"]:.3f}', 12)]
    parts.append('</g></svg>')
    return "\n".join(parts) + "\n"


def timing_components(record):
    subgoal = record["subgoal_generation_seconds"]
    interface = record["interface_seconds"] - subgoal
    values = [record["agent_seconds"], record["tool_seconds"], interface, subgoal, record["action_seconds"]]
    residual = record["observation_to_action_seconds"] - sum(values)
    if min(*values, residual) < -1e-6:
        raise ValueError("Inconsistent live timing components")
    return [max(0.0, value) for value in (*values, residual)]


def latency_breakdown(timing):
    colors = ("#365f91", "#a56430", "#487c85", "#9162a2", "#53916a", "#a4a9b0")
    names = ("Agent", "Tool", "Interface", "Subgoal generation", "Action", "Other")
    means = {}
    for method in LIVE:
        rows = [timing_components(r) for r in timing["records"] if r["arm"] == method]
        if not rows:
            raise ValueError("Missing live timing records")
        means[method] = [sum(values) / len(rows) for values in zip(*rows)]
    limit = max(0.1, math.ceil(max(map(sum, means.values())) * 2) / 2)
    parts = svg_start(950, 390, "Mean live latency components",
        "Stacked bars sum the mean elapsed times of the measured stages.")
    parts += [label(20, 30, "Mean observation-to-action time", 22, 'font-weight="bold"'),
              label(20, 51, "Resident models, seconds per trial", 13)]
    for i, method in enumerate(LIVE):
        y = 72 + 39 * i
        parts.append(label(20, y + 17, NAMES[method]))
        offset = 190
        for value, color in zip(means[method], colors):
            width = 640 * value / limit
            parts.append(f'<rect x="{offset:.2f}" y="{y}" width="{width:.2f}" height="23" fill="{color}"/>')
            offset += width
        parts.append(label(842, y + 17, f"{sum(means[method]):.3f}", 12))
    for i, (name, color) in enumerate(zip(names, colors)):
        x, y = 20 + (i % 3) * 290, 316 + (i // 3) * 30
        parts += [f'<rect x="{x}" y="{y}" width="15" height="15" fill="{color}"/>',
                  label(x + 22, y + 13, name, 13)]
    parts.append("</g></svg>")
    return "\n".join(parts) + "\n"


def csv_data(tasks):
    columns = ("task", "family", "interface", "episodes", "successes", "pairs", "both_success",
               "pair_ci_low", "pair_ci_high", "pair_wilson_low", "pair_wilson_high", "wrong_target", "target_lifts", "correct_first_lifts",
               "wrong_first_lifts", "no_first_lift", "no_detected_lift_failures", "wrong_first_lift_failures",
               "placement_failures", "first_action_change", "policy_p50_s", "policy_p95_s")
    rows = []
    for task, summary in enumerate(tasks):
        for method, groups in summary["summaries"].items():
            for family, e in groups.items():
                lift = e["lift_proxy"] or {}
                failures = lift.get("failure_types", {})
                rows.append(dict(zip(columns, (task, family, method, e["episodes"], e["successes"], e["pairs"],
                    e["both_success"], *e["pair_success_ci95"], *e["pair_success_wilson_ci95"], e["wrong_target"], lift.get("target_lifts"),
                    lift.get("correct_first_lifts"), lift.get("wrong_first_lifts"), lift.get("no_first_lift"),
                    failures.get("no_detected_lift"), failures.get("wrong_first_lift"), failures.get("placement_failure"),
                    e["paired_first_action_mean_absolute_change"], e["policy_step_seconds"]["p50"],
                    e["policy_step_seconds"]["p95"]))))
    return columns, rows


def result_markdown(tasks, timing, offline):
    out = ["# Stage 1 results", "",
        "The primary endpoint is success for both assignments in a matched scene pair. Each task and family has 20 pairs. "
        "Task 0 is exploratory because a pilot informed controller redesign. Task 1 was held out from training.", "",
        "![Paired success](figures/pair_success.svg)", "",
        "## Closed-loop results", "",
        "| Interface | Task 0 tool | Task 0 history | Task 1 tool | Task 1 history |",
        "|---|---:|---:|---:|---:|"]
    for method in METHODS:
        out.append("| " + NAMES[method] + " | " + " | ".join(pair(tasks[t]["summaries"][method][f])
                    for t in (0, 1) for f in FAMILIES) + " |")
    out += ["", "The table reports both-success counts over scene pairs. Episode successes, wrong placements, "
        "lift proxies, policy-step latency and first-action changes are in [METRICS.csv](../METRICS.csv).",
        "", "## Paired differences", "",
        "Differences are four-layer latent minus the named interface in percentage points. "
        "Intervals use 2,000 paired scene bootstrap resamples within each family with seed 7. "
        "Individual Wilson intervals are in the CSV. Bootstrap intervals can collapse at the boundary and do not establish equivalence.", "",
        "| Comparator | Task 0 tool | Task 0 history | Task 1 tool | Task 1 history |",
        "|---|---:|---:|---:|---:|"]
    for method in ("current", "subgoal", "generated", "text", "structured", "latent_last", "latent_swap"):
        cells = []
        for t in (0, 1):
            for family in FAMILIES:
                d = tasks[t]["latent_minus"][method][family]
                low, high = d["ci95"]
                cells.append(f'{100*d["pair_success_difference"]:+.1f} [{100*low:+.1f}, {100*high:+.1f}]')
        out.append("| " + NAMES[method] + " | " + " | ".join(cells) + " |")
    out += ["", "## Live interface timing", "",
        "The timer starts with an in-memory observation and resident models. It includes prompted agent generation, "
        "actual tool dispatch and any replay or generated subgoal. Camera acquisition and simulator reset are excluded.",
        "", "![Latency](figures/latency.svg)", "", "![Latency breakdown](figures/latency_breakdown.svg)", "",
        "| Interface | Trials | Median s | p95 s |", "|---|---:|---:|---:|"]
    for method in LIVE:
        e = timing["summary"][method]["observation_to_action_seconds"]
        out.append(f'| {NAMES[method]} | {e["n"]} | {e["p50"]:.4f} | {e["p95"]:.4f} |')
    out += ["", "## Offline action errors", "",
        "Errors use normalized seven-dimensional actions at valid horizon positions. "
        "The same demonstration can occur in both context families.", "",
        "| Interface | Task 0 MSE | Task 1 MSE | Task 0 gripper accuracy | Task 1 gripper accuracy |",
        "|---|---:|---:|---:|---:|"]
    for method in METHODS:
        a, b = (offline[t][method] for t in (0, 1))
        out.append(f'| {NAMES[method]} | {a["action_mse"]:.5f} | {b["action_mse"]:.5f} | '
                   f'{percent(a["gripper_accuracy"])} | {percent(b["gripper_accuracy"])} |')
    out += ["", "## Controls and limitations", "",
        "Swapped contexts, irrelevant metadata, the last-layer ablation and the unguarded controller are included in "
        "the per-task summaries. The lift proxy requires sustained rise, gripper closure and end-effector proximity. "
        "It is not a contact measurement. Early uninstrumented jobs use verified repeat runs for this proxy.",
        "", "The agent was prompted to call controlled tools. Both families share expert trajectories and the two "
        "tasks share object categories. All policies use one training seed and a task-specific release guard. "
        "The generated-subgoal comparison was added after the primary matrix was fixed.", "",
        "[Task 0 summary](runs/STAGE1_task0_summary.json) · [Task 1 summary](runs/STAGE1_task1_summary.json) · "
        "[Timing](runs/G22_live_interfaces.json) · [Resources](runs/STAGE1_resources.json) · [Videos](VIDEOS.md)", ""]
    return "\n".join(out)


def latex_results(tasks, timing):
    names = {m: NAMES[m].replace(",", "") for m in METHODS}
    out = [r"The primary endpoint requires both assignments in a matched scene pair to succeed. "
           r"Each column contains 20 pairs. Task 0 is exploratory because its pilot informed the controller design.", "",
           r"\begin{table}[ht]\centering", r"\caption{Stable paired successes by task and context.}",
           r"\begin{tabular}{lrrrr}\toprule", r"Interface & T0 tool & T0 history & T1 tool & T1 history \\\midrule"]
    for m in METHODS:
        vals = [pair(tasks[t]["summaries"][m][f]) for t in (0, 1) for f in FAMILIES]
        out.append(names[m] + " & " + " & ".join(vals) + r" \\")
    out += [r"\bottomrule\end{tabular}\end{table}", "",
            r"Paired bootstrap intervals, episode outcomes and context-swap controls are reported in the public results. "
            r"All methods share a release guard. The generated-subgoal comparison was added after the primary matrix was fixed.",
            "", r"\begin{table}[ht]\centering", r"\caption{Live observation-to-action timing in seconds.}",
            r"\begin{tabular}{lrrr}\toprule", r"Interface & $n$ & Median & p95 \\\midrule"]
    for m in LIVE:
        e = timing["summary"][m]["observation_to_action_seconds"]
        out.append(names[m] + f' & {e["n"]} & {e["p50"]:.3f} & {e["p95"]:.3f}' + r" \\")
    out += [r"\bottomrule\end{tabular}\end{table}",
            r"Timing includes actual tool dispatch and model generation where applicable. "
            r"Latent extraction replays the full input. Model loading, camera acquisition and reset are excluded.", ""]
    return "\n".join(out)


def gallery(root, tasks):
    md = ["# Recorded simulator episodes", "",
          "The clips were selected by scene before test outcomes were examined. They contain actual simulator RGB "
          "observations at 10 frames per second, resized from 64 × 64 with nearest-neighbor scaling. "
          "Both targets and both interfaces are shown, including failures.", ""]
    cards = []
    for task in (0, 1):
        for method in ("text", "latent"):
            group = f"G14_t{task}_{method}"
            report = read(root / "research" / "runs" / ("STAGE1_" + group + "_rollouts.json"))
            md += [f"## Task {task} · {NAMES[method]}", ""]
            for ep in report["episodes"]:
                video = ep.get("video")
                if not video:
                    continue
                target = root / "research" / "videos" / video
                if not target.is_file():
                    raise FileNotFoundError(target)
                outcome = "success" if ep["outcome"]["success"] else "failure"
                caption = f'{ep["key"]} · {outcome}'
                md.append(f"- [{caption}](videos/{video})")
                cards.append(f'<figure data-task="{task}" data-family="{ep["family"]}">'
                    f'<video controls preload="none" src="videos/{html.escape(video)}"></video>'
                    f'<figcaption>Task {task} · {html.escape(NAMES[method])} · {html.escape(caption)}</figcaption></figure>')
            md.append("")
    if len(cards) != 16:
        raise ValueError("Expected 16 prespecified clips")
    comparisons = read(root / "research/runs/STAGE1_video_comparisons.json")["comparisons"]
    md += ["## Annotated comparisons", "",
           "The panels use actual simulator recordings aligned at rollout start. Shorter clips hold their final frame. "
           "Tool captions summarize the recorded calls and returns.", "",
           "[Recorded tool traces](runs/STAGE1_video_tool_traces.json) · "
           "[Comparison provenance](runs/STAGE1_video_comparisons.json)", ""]
    for item in comparisons:
        video = item["output"]
        if not (root / "research" / video).is_file():
            raise FileNotFoundError(video)
        caption = f'Task {item["task"]} · scene {item["scene"]} · text and latent'
        md.append(f"- [{caption}]({video})")
        cards.append(f'<figure data-task="{item["task"]}" data-family="tool">'
            f'<video controls preload="none" src="{html.escape(video)}"></video>'
            f'<figcaption>{html.escape(caption)} · annotated recording</figcaption></figure>')
    return "\n".join(md), "\n".join(cards)


def dashboard(tasks, cards):
    rows = []
    for task, data in enumerate(tasks):
        for method in METHODS:
            for family in FAMILIES:
                e = data["summaries"][method][family]
                rows.append(f'<tr data-task="{task}" data-family="{family}"><td>{task}</td><td>{family}</td>'
                    f'<td>{html.escape(NAMES[method])}</td><td>{pair(e)}</td><td>{e["successes"]}/{e["episodes"]}</td>'
                    f'<td>{e["wrong_target"]}</td></tr>')
    return """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ACAA Stage 1 research dashboard</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;color:#203044;background:#f4f7fa;margin:0}
main{max-width:1120px;margin:auto;padding:24px}section{background:white;border-radius:12px;padding:20px;margin:16px 0}
a{color:#086b83}img,video{max-width:100%}table{border-collapse:collapse;width:100%}
td,th{text-align:left;padding:7px;border-bottom:1px solid #d9e1e8}select{padding:7px;margin:6px}
.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}
figure{margin:0;background:#f4f7fa;padding:8px;border-radius:8px}figcaption{font-size:13px}
[hidden]{display:none!important}
</style></head><body><main>
<h1>Agent-Conditioned Action Adapter</h1><p>Stage 1 research dashboard</p>
<nav><a href="STAGE1_RESULTS.md">Results</a> · <a href="../FINAL_REPORT.md">Technical report</a> ·
<a href="../paper/Agent-Conditioned-Action-Adapter_stage1.pdf">Paper PDF</a> ·
<a href="RESEARCH_TIMELINE.md">Timeline</a> · <a href="NEGATIVE_RESULTS.md">Failures</a> ·
<a href="runs/STAGE1_video_tool_traces.json">Recorded tool traces</a></nav>
<section><h2>Architecture</h2><img src="figures/architecture.svg" alt="Agent to policy architecture"></section>
<section><h2>Paired success</h2><img src="figures/pair_success.svg" alt="Paired success by task and context">
<label>Task <select id="task"><option value="">All</option><option>0</option><option>1</option></select></label>
<label>Context <select id="family"><option value="">All</option><option>tool</option><option>history</option></select></label>
<table><thead><tr><th>Task</th><th>Context</th><th>Interface</th><th>Pairs</th><th>Episodes</th><th>Wrong target</th></tr></thead>
<tbody>""" + "\n".join(rows) + """</tbody></table></section>
<section><h2>Latency</h2><img src="figures/latency.svg" alt="Live interface latency"><img src="figures/latency_breakdown.svg" alt="Mean latency components"></section>
<section><h2>Training</h2><img src="figures/stage1_training.svg" alt="Validation loss by epoch"></section>
<section><h2>Recorded episodes</h2><p>Prespecified scenes and both targets, including failures.</p>
<div class="gallery">""" + cards + """</div></section>
<script>
function filter(){const t=document.getElementById('task').value,f=document.getElementById('family').value;
document.querySelectorAll('[data-task]').forEach(e=>{e.hidden=!!((t&&e.dataset.task!==t)||(f&&e.dataset.family!==f))})}
document.getElementById('task').addEventListener('change',filter);
document.getElementById('family').addEventListener('change',filter);
</script></main></body></html>
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    args = p.parse_args()
    root = args.root
    runs = root / "research" / "runs"
    tasks = [read(runs / f"STAGE1_task{t}_summary.json") for t in (0, 1)]
    timing = read(runs / "G22_live_interfaces.json")
    offline = []
    for t in (0, 1):
        arms = read(runs / f"G17_t{t}_offline.json")["arms"]
        arms.update(read(runs / f"G24_t{t}_offline.json")["arms"])
        offline.append(arms)
    columns, rows = csv_data(tasks)
    with (root / "METRICS.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write(root / "research/figures/pair_success.svg", success_svg(tasks))
    write(root / "research/figures/latency.svg", latency_svg(timing))
    write(root / "research/figures/latency_breakdown.svg", latency_breakdown(timing))
    write(root / "research/STAGE1_RESULTS.md", result_markdown(tasks, timing, offline))
    write(root / "paper/results.tex", latex_results(tasks, timing))
    write(root / "research/figures/stage1_training.svg", training_svg(load_arms(runs)))
    videos, cards = gallery(root, tasks)
    write(root / "research/VIDEOS.md", videos)
    write(root / "research/dashboard.html", dashboard(tasks, cards))


if __name__ == "__main__":
    main()
