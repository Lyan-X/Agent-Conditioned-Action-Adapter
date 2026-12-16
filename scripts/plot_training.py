"""Plot measured validation losses from a training report as a standalone SVG."""
import argparse
import html
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = json.loads(args.report.read_text())
    arms = report["arms"]
    colors = ["#396ab1", "#da7c30", "#3e9651", "#8b5fbf"]
    ymax = max(r["validation_loss"] for a in arms.values() for r in a["history"]) * 1.1
    xmax = max(r["epoch"] for a in arms.values() for r in a["history"])
    left, top, width, height = 80, 35, 690, 350
    def x(epoch): return left + width * (epoch - 1) / max(1, xmax - 1)
    def y(value): return top + height * (1 - value / ymax)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="860" height="465" viewBox="0 0 860 465">',
             '<rect width="860" height="465" fill="white"/>',
             '<g font-family="sans-serif" font-size="14" fill="#222">']
    for i in range(6):
        value = ymax * i / 5
        yy = y(value)
        parts += [f'<path d="M{left} {yy:.2f}h{width}" stroke="#ddd"/>',
                  f'<text x="{left-10}" y="{yy+5:.2f}" text-anchor="end">{value:.3f}</text>']
    for epoch in range(1, xmax + 1, max(1, xmax // 6)):
        xx = x(epoch)
        parts.append(f'<text x="{xx:.2f}" y="{top+height+22}" text-anchor="middle">{epoch}</text>')
    parts.append(f'<path d="M{left} {top}v{height}h{width}" fill="none" stroke="#222"/>')
    parts.append('<text x="425" y="430" text-anchor="middle">Epoch</text>')
    label = 'Validation waypoint loss' if report.get('kind') == 'waypoint' else 'Validation weighted MSE'
    parts.append(f'<text transform="translate(20 210) rotate(-90)" text-anchor="middle">{label}</text>')
    parts.append('<text x="425" y="22" font-size="17" text-anchor="middle">ACAA interface training</text>')
    for i, (name, arm) in enumerate(arms.items()):
        points = " ".join(f'{x(r["epoch"]):.2f},{y(r["validation_loss"]):.2f}' for r in arm["history"])
        color = colors[i % len(colors)]
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
        lx = 105 + i * 170
        parts.append(f'<path d="M{lx} 450h22" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{lx+29}" y="455">{html.escape(name)}</text>')
    parts.append("</g></svg>")
    args.output.write_text("\n".join(parts) + "\n")


if __name__ == "__main__":
    main()
