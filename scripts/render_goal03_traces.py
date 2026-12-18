"""Render sampled CPU oracle telemetry as labeled 2D diagnostic videos."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE = (960, 580)
FPS = 12
HOLD = 8
COLORS = {"eef_position": "#2368b5", "object_position": "#c46520", "goal": "#39835e"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(samples, index, row):
    image = Image.new("RGB", SIZE, "#f5f7fa")
    draw = ImageDraw.Draw(image)
    title = ImageFont.load_default(size=24)
    font = ImageFont.load_default(size=17)
    small = ImageFont.load_default(size=14)
    draw.text((28, 16), "CPU privileged oracle | sampled telemetry", fill="#172638", font=title)
    draw.text((28, 49), "2D world-coordinate projections, no camera or learned policy", fill="#394a5d", font=font)
    current = samples[index]
    draw.text((28, 79), f"Task {row['task']}  Seed {row['seed']}  Variant {row['variant']}  "
              f"Step {current['step']}  Phase {current['phase']}", fill="#172638", font=font)
    draw.text((28, 104), f"Sample {index + 1}/{len(samples)}  |  "
              f"grasp proxy {current['grasp_proxy']}  |  "
              f"native goal {current['correct_goal']}  |  final {row['termination']}", fill="#394a5d", font=small)
    points = np.asarray([s[k] for s in samples for k in COLORS], dtype=float)
    lo, hi = points.min(axis=0), points.max(axis=0)
    center = (lo + hi) / 2
    scale = min(350 / max(hi[0] - lo[0] + .06, .10),
                260 / max(hi[1] - lo[1] + .06, .10),
                260 / max(hi[2] - lo[2] + .06, .10))
    for box, axis, name in [((65, 172, 435, 452), 1, "World XY"),
                             ((535, 172, 905, 452), 2, "World XZ")]:
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        def point(v):
            return (cx + (v[0] - center[0]) * scale, cy - (v[axis] - center[axis]) * scale)
        draw.text((x0, y0 - 27), name + " (m)", fill="#172638", font=font)
        draw.rectangle(box, fill="#ffffff", outline="#9aa9b9", width=2)
        for t in range(1, 5):
            x = x0 + (x1 - x0) * t / 5
            y = y0 + (y1 - y0) * t / 5
            draw.line((x, y0, x, y1), fill="#e1e7ed")
            draw.line((x0, y, x1, y), fill="#e1e7ed")
        for t in range(1, 5):
            px = x0 + (x1 - x0) * t / 5
            py = y1 - (y1 - y0) * t / 5
            vx = center[0] + (px - cx) / scale
            vy = center[axis] + (cy - py) / scale
            draw.text((px, y1 + 3), f"{vx:.2f}", fill="#394a5d", font=small, anchor="mt")
            draw.text((x0 - 5, py), f"{vy:.2f}", fill="#394a5d", font=small, anchor="rm")
        draw.text((cx, y1 + 25), "x (m)", fill="#394a5d", font=small, anchor="mt")
        for field in ("eef_position", "object_position"):
            pts = [point(s[field]) for s in samples[:index + 1]]
            if len(pts) > 1:
                draw.line(pts, fill=COLORS[field], width=2)
            for x, y in pts:
                draw.ellipse((x-3, y-3, x+3, y+3), fill=COLORS[field])
            x, y = pts[-1]
            draw.ellipse((x-6, y-6, x+6, y+6), fill=COLORS[field], outline="#ffffff", width=2)
        x, y = point(current["goal"])
        draw.line((x-7, y, x+7, y), fill=COLORS["goal"], width=3)
        draw.line((x, y-7, x, y+7), fill=COLORS["goal"], width=3)
    for x, label, color in [(30, "End effector", COLORS["eef_position"]),
                              (250, "Target object", COLORS["object_position"]),
                              (480, "Controller waypoint", COLORS["goal"])]:
        draw.ellipse((x, 503, x+12, 515), fill=color)
        draw.text((x+18, 499), label, fill="#172638", font=small)
    draw.text((28, 543), "Recorded samples held for display. Lines connect samples; playback is not real time.",
              fill="#394a5d", font=small)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output-dir", required=True)
    a = p.parse_args()
    source = Path(a.input)
    rows = [json.loads(l) for l in source.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    episodes = [r for r in rows if r.get("type") == "oracle_episode" and r.get("status") == "completed"]
    selected = [("success", next(r for r in episodes if r["success"])),
                ("failure", next(r for r in episodes if not r["success"]))]
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    entries = []
    for label, row in selected:
        path = out / (label + ".mp4")
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
        if not writer.isOpened():
            raise RuntimeError("MP4 encoder unavailable")
        try:
            for i in range(len(row["samples"])):
                frame = render(row["samples"], i, row)
                for _ in range(HOLD):
                    writer.write(frame)
        finally:
            writer.release()
        video = cv2.VideoCapture(str(path))
        try:
            ok, _ = video.read()
            frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
            if not ok or frames != len(row["samples"]) * HOLD:
                raise RuntimeError("Video validation failed")
        finally:
            video.release()
        entries.append({"label": label, "file": path.name, "sha256": digest(path),
                        "task": row["task"], "seed": row["seed"], "variant": row["variant"],
                        "termination": row["termination"], "samples": len(row["samples"]),
                        "frames": frames})
    manifest = {"source_sha256": digest(source), "scope": "Recorded CPU oracle telemetry, no camera",
                "selection": "First completed success and first completed failure in source order",
                "fps": FPS, "frames_per_sample": HOLD, "videos": entries}
    with (out / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
