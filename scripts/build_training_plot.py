"""Draw training and validation curves from the recorded policy reports."""
import argparse
import html
import json
import math
from pathlib import Path

COLORS = {"current": "#557394", "subgoal": "#b87930", "generated": "#9856a0",
          "text": "#167f8b", "structured": "#829039", "latent": "#c34d45",
          "latent_last": "#6561ad"}


def load_arms(runs):
    arms = {}
    for name in ("G7_20261216_001_training.json", "G7sub_20261216_001_training.json",
                 "G13_20261216_001_training.json", "G21_generated_training.json"):
        arms.update(json.loads((runs / name).read_text(encoding="utf-8"))["arms"])
    return arms


def training_svg(arms):
    labels = {"current": "Current", "subgoal": "Rendered subgoal", "generated": "Generated subgoal",
              "text": "Full text", "structured": "Structured", "latent": "Latent, four layers",
              "latent_last": "Latent, last layer"}
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="510" viewBox="0 0 1060 510" role="img">',
             '<title>Stage 1 training and validation losses</title>',
             '<desc>Recorded losses on a logarithmic scale. Dots mark selected validation epochs.</desc>',
             '<rect width="1060" height="510" fill="white"/>',
             '<g font-family="Arial, sans-serif" fill="#203044">',
             '<text x="24" y="35" font-size="24" font-weight="bold">Training and validation losses</text>',
             '<text x="24" y="57" font-size="13">Logarithmic scale · seed 7 · dots mark selected checkpoints</text>']
    for panel, field in enumerate(("train_loss", "validation_loss")):
        values = [h[field] for arm in COLORS for h in arms[arm]["history"]]
        low = math.floor(math.log10(min(values)))
        high = math.ceil(math.log10(max(values)))
        if low == high:
            high += 1
        x0, y0, width, height = 65 + panel * 520, 95, 425, 295
        sx = lambda epoch: x0 + (epoch - 1) / 59 * width
        sy = lambda value: y0 + (high - math.log10(value)) / (high - low) * height
        parts.append(f'<text x="{x0}" y="82" font-size="17" font-weight="bold">{"Training" if panel == 0 else "Validation"}</text>')
        for power in range(low, high + 1):
            y = sy(10 ** power)
            parts += [f'<path d="M{x0} {y:.1f}h{width}" stroke="#d9e1e8"/>',
                      f'<text x="{x0-8}" y="{y+4:.1f}" text-anchor="end" font-size="12">{10**power:g}</text>']
        for epoch in (1, 10, 20, 30, 40, 50, 60):
            x = sx(epoch)
            parts += [f'<path d="M{x:.1f} {y0}v{height}" stroke="#edf1f4"/>',
                      f'<text x="{x:.1f}" y="{y0+height+19}" text-anchor="middle" font-size="12">{epoch}</text>']
        parts.append(f'<text x="{x0+width/2}" y="{y0+height+39}" text-anchor="middle" font-size="13">Epoch</text>')
        for arm, color in COLORS.items():
            history = arms[arm]["history"]
            points = " ".join(f'{sx(h["epoch"]):.2f},{sy(h[field]):.2f}' for h in history)
            parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2" opacity=".9"/>')
            if panel == 1:
                best = min(history, key=lambda h: h["validation_loss"])
                parts.append(f'<circle cx="{sx(best["epoch"]):.2f}" cy="{sy(best[field]):.2f}" r="3.7" fill="{color}"/>')
    for i, (arm, color) in enumerate(COLORS.items()):
        x, y = 24 + (i % 4) * 255, 458 + (i // 4) * 27
        parts += [f'<path d="M{x} {y}h20" stroke="{color}" stroke-width="3"/>',
                  f'<text x="{x+27}" y="{y+4}" font-size="13">{html.escape(labels[arm])}</text>']
    return "\n".join(parts + ["</g></svg>"]) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    with a.output.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(training_svg(load_arms(a.runs)))


if __name__ == "__main__":
    main()
