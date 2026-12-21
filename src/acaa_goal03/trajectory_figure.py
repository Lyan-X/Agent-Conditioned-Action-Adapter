"""Plot a matched pair of recorded simulator end-effector trajectories."""
import argparse
from html import escape
import json
from pathlib import Path

from .context_analysis import evidence


def render(directory):
    directory = Path(directory)
    raw, _ = evidence(directory, "G")
    normalized, _ = evidence(directory, "GN")
    key = lambda r: (r["layout"], r["family"], r["variant"])
    original = {key(r): r for r in raw[1:]}
    candidates = [r for r in normalized[1:] if r["success"] and key(r) in original
                  and original[key(r)].get("trace") and r.get("trace")]
    if not candidates:
        raise ValueError("No matched trajectory")
    right = sorted(candidates, key=key)[0]
    left = original[key(right)]
    traces = [r["trace"][10:] for r in (left, right)]
    points = [s["eef_position"] for t in traces for s in t if s.get("eef_position")]
    objects = left["trace"][9].get("objects", {})
    points += [v["position"] for v in objects.values()]
    if not points or not objects:
        raise ValueError("Missing telemetry")
    xmin, xmax = min(p[0] for p in points) - .05, max(p[0] for p in points) + .05
    ymin, ymax = min(p[1] for p in points) - .05, max(p[1] for p in points) + .05
    scale = min(370 / (xmax-xmin), 270 / (ymax-ymin))
    def xy(p, x):
        return x + (p[0]-xmin)*scale, 335 - (p[1]-ymin)*scale
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="420" viewBox="0 0 940 420">',
        '<rect width="940" height="420" fill="#fff"/>',
        '<g font-family="sans-serif" fill="#172b4d">',
        '<text x="30" y="28" font-size="19">Recorded simulation trajectories</text>',
        '<text x="30" y="49" font-size="13">' + escape(" / ".join(map(str, key(right)))) +
        ' · world XY projection, metres</text>']
    for i, (row, trace) in enumerate(zip((left, right), traces)):
        x = 40 + i * 470
        svg.append(f'<rect x="{x}" y="70" width="420" height="280" rx="5" fill="#f5f7fa" stroke="#c5cdd8"/>')
        svg.append(f'<text x="{x+8}" y="91" font-size="14">' +
                   escape(("G original" if i == 0 else "GN normalized") +
                          " · " + ("success" if row["success"] else str(row.get("failure")))) + '</text>')
        coords = [xy(s["eef_position"], x+12) for s in trace if s.get("eef_position")]
        svg.append('<polyline fill="none" stroke="#2563eb" stroke-width="2" points="' +
                   " ".join(f"{a:.2f},{b:.2f}" for a, b in coords) + '"/>')
        if coords:
            a,b = coords[0]
            svg.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="4" fill="#1d4ed8"/>')
        for j, (name, info) in enumerate(sorted(objects.items())):
            a,b = xy(info["position"], x+12)
            svg.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="6" fill="#d97706"/>')
            svg.append(f'<text x="{x+8}" y="{370+17*j}" font-size="12">' +
                       escape(chr(65+j) + " " + name) + '</text>')
            svg.append(f'<text x="{a+8:.2f}" y="{b-5:.2f}" font-size="11">' + chr(65+j) + '</text>')
    svg.append('<text x="30" y="410" font-size="11">Blue: end effector after stabilization. Orange: initial object positions. Shared scale.</text></g></svg>')
    return "\n".join(svg) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory")
    p.add_argument("output")
    a = p.parse_args()
    with Path(a.output).open("x", encoding="utf8") as f:
        f.write(render(a.directory))


if __name__ == "__main__":
    main()
