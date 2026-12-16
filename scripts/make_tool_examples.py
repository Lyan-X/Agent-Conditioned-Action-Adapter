"""Export minimal actual tool-call examples without raw conversations or images."""
import argparse
import json
from pathlib import Path
import re


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--contexts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    data = json.loads((a.contexts / "manifest.json").read_text())
    rows = sorted(data["records"], key=lambda r: (r["initial"], r["family"], r["key"]))
    first = min(r["initial"] for r in rows)
    examples = []
    for r in rows:
        if r["initial"] != first:
            continue
        match = re.search(r"<tool_call>.*?</tool_call>", r["generated_reply"], re.S)
        examples.append({k: r[k] for k in ("key", "family", "tool", "arguments", "result",
                          "input_sha256", "tool_span", "positions", "layers")} |
                        {"generated_call": match.group(0) if match else None})
    a.output.write_text(json.dumps({"model_revision": data["model_revision"], "examples": examples},
                                   indent=2) + "\n")


if __name__ == "__main__":
    main()
