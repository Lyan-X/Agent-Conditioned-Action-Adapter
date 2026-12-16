"""Summarize literal descriptor agreement for generated subgoals."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--contexts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = json.loads((args.contexts / "manifest.json").read_text(encoding="utf-8"))["records"]
    groups = {}
    descriptors = ("closer to the plate", "farther from the plate")
    for split in ("train", "validation", "test"):
        for family in ("tool", "history"):
            part = [r for r in rows if r["split"] == split and r["family"] == family]
            if not part:
                continue
            matches = [tuple(d for d in descriptors if d in r["generated_subgoal"].lower()) for r in part]
            groups[split + "_" + family] = {
                "n": len(part),
                "literal_correct_only": sum(m == (r["structured_descriptor"],) for m, r in zip(matches, part)),
                "literal_wrong_only": sum(len(m) == 1 and m[0] != r["structured_descriptor"] for m, r in zip(matches, part)),
                "ambiguous_or_missing": sum(len(m) != 1 for m in matches),
                "empty": sum(not r["generated_subgoal"].strip() for r in part),
                "tokens_p50": float(np.percentile([r["subgoal_tokens"] for r in part], 50)),
                "generation_seconds_p50": float(np.percentile([r["subgoal_seconds"] for r in part], 50))}
    result = {"definition": "Literal descriptor match only, not a semantic correctness judgment.",
              "groups": groups}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
