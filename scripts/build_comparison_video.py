"""Compose labeled views of actual Stage 1 simulator recordings.

The originals remain unchanged. Tool captions come from recorded calls.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def duration(path):
    result = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                             "-of", "json", str(path)], check=True, capture_output=True, text=True)
    return float(json.loads(result.stdout)["format"]["duration"])


def caption(trace, interface, success):
    if trace["tool"] != "lookup_assignment" or trace["arguments"] != {"order_id": "current"}:
        raise ValueError("Unexpected recorded tool call")
    target = trace["result"]["assigned_bowl"]
    if target not in ("closer to the plate", "farther from the plate"):
        raise ValueError("Unexpected recorded tool result")
    if interface not in ("text", "latent"):
        raise ValueError("Unexpected interface")
    name = "Full text" if interface == "text" else "Latent"
    return (name + (" - stable success" if success else " - unsuccessful"),
            "lookup_assignment order_id=current", "Returned " + target)


def panel_filter(index, seconds, font, labels):
    draw = []
    for y, size, label in zip((5, 28, 51), (17, 14, 14), labels):
        draw.append(f"drawtext=fontfile={font}:text='{label}':fontsize={size}:fontcolor=white:x=12:y={y}")
    return (f"[{index}:v]fps=10,tpad=stop_mode=clone:stop_duration={seconds},"
            f"trim=duration={seconds},setpts=PTS-STARTPTS,scale=256:256:flags=neighbor,"
            "pad=420:350:82:82:color=0x172433," + ",".join(draw) + f"[p{index}]")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--font", type=Path, required=True)
    args = p.parse_args()
    root = args.candidate
    traces = read(root / "runs/STAGE1_video_tool_traces.json")["tasks"]
    out = root / "videos/comparisons"
    out.mkdir(parents=True, exist_ok=False)
    manifest = []
    for task, scene in ((0, 30), (1, 0)):
        paths, labels, keys = [], [], []
        for side in ("far", "near"):
            key = f"{scene:03}_{side}_tool"
            trace = traces[str(task)][key]
            for method in ("text", "latent"):
                report = read(root / "runs" / f"STAGE1_G14_t{task}_{method}_rollouts.json")
                episode = next(e for e in report["episodes"] if e["key"] == key)
                path = root / "videos" / episode["video"]
                if not path.is_file():
                    raise FileNotFoundError(path)
                paths.append(path)
                labels.append(caption(trace, method, episode["outcome"]["success"]))
                keys.append({"key": key, "interface": method, "source": episode["video"]})
        seconds = math.ceil(max(duration(path) for path in paths) * 10) / 10
        filters = [panel_filter(i, seconds, args.font, label) for i, label in enumerate(labels)]
        filters += ["[p0][p1]hstack=inputs=2[r0]", "[p2][p3]hstack=inputs=2[r1]",
                    "[r0][r1]vstack=inputs=2[out]"]
        target = out / f"task{task}_scene{scene:03}_interfaces.mp4"
        command = ["ffmpeg", "-nostdin", "-n", "-hide_banner", "-loglevel", "error"]
        for path in paths:
            command += ["-i", str(path)]
        command += ["-filter_complex_threads", "1", "-filter_complex", ";".join(filters),
                    "-map", "[out]", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                    "-pix_fmt", "yuv420p", "-threads", "2", "-movflags", "+faststart", str(target)]
        subprocess.run(command, check=True)
        manifest.append({"task": task, "scene": scene, "output": target.relative_to(root).as_posix(),
                         "duration_seconds": seconds, "sources": keys})
    with (root / "runs/STAGE1_video_comparisons.json").open("x", encoding="utf-8") as stream:
        json.dump({"note": "Actual 10 fps simulator clips, aligned at rollout start. Shorter clips hold their last frame. "
                           "Captions summarize recorded tool calls and outcomes.", "comparisons": manifest},
                  stream, indent=2)
        stream.write("\n")
    print("Created", len(manifest), "annotated comparisons")


if __name__ == "__main__":
    main()
