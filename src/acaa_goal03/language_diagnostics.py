"""Construct separately labeled text diagnostics for the fixed reviewed S2 pilot."""
import argparse
from collections import Counter
import json
from pathlib import Path

from acaa_goal03.benchmark import make_case, baseline_text
from acaa_goal03.s2_review import review


def diagnostic(row):
    """Never change the original. Only append a placement when identity is clear and correct."""
    annotation = review(row)
    case = make_case(row["family"], 0, row["variant"])
    target = ("near", "far")[row["variant"]]
    original = row["final_text"]
    result = {"case": row["case"], "arm": row["arm"], "status": row["status"],
              "original": original, "annotation": annotation,
              "reference": baseline_text(case, "F"),
              "paraphrase": "Place " + case.expected_target + " on " + case.expected_destination + ".",
              "placement_only_repair": None}
    if annotation["target"] != target:
        result["repair_status"] = "ineligible_target_or_no_output"
    elif annotation["placement"] in ("missing", "ambiguous"):
        result["placement_only_repair"] = original + " Place it on " + case.expected_destination + "."
        result["repair_status"] = "appended_explicit_placement"
    else:
        result["repair_status"] = "already_explicit"
    return result


def audit(rows):
    result = [diagnostic(row) for row in rows if row["record_type"] == "generation"]
    return {"scope": "Post hoc text-only diagnostic inputs. No repaired text was executed.",
            "repair_status": dict(Counter(row["repair_status"] for row in result)), "rows": result}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]
    result = audit(rows)
    with Path(args.output).open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
