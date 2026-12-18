"""Post hoc, conservative human review of the fixed extended pilot's text."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics

# These exact outputs were manually inspected after the pilot. Unknown text fails review.
REVIEW = {
    "Move the black bowl closer to the plate onto the plate.": ("near", "explicit"),
    "Move the black bowl farther from the plate onto the plate.": ("far", "explicit"),
    "Move the black bowl closer to the plate.": ("ambiguous", "missing"),
    "Move the black bowl farther from the plate to the plate.": ("far", "ambiguous"),
    "Place the black bowl farther from the plate onto the plate.": ("far", "explicit"),
    "Move the black bowl farther from the plate closer to the plate.": ("far", "ambiguous"),
}


def review(row):
    if row["status"] != "completed" or not row["final_text"]:
        return {"category": "no_output", "target": "missing", "placement": "missing"}
    text = row["final_text"]
    if text not in REVIEW:
        raise ValueError("Unreviewed output: " + text)
    target, placement = REVIEW[text]
    expected = ("near", "far")[row["variant"]]
    if target not in ("near", "far"):
        category = "ambiguous"
    elif target != expected:
        category = "wrong_target"
    elif placement != "explicit":
        category = "ambiguous"
    else:
        category = "strict_complete"
    return {"category": category, "target": target, "placement": placement}


def summarize(rows):
    g = [r for r in rows if r["record_type"] == "generation"]
    keys = [(r["case"], r["arm"]) for r in g]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate case and arm")
    groups = defaultdict(list)
    by_case = defaultdict(dict)
    required = {"C1": {"lookup_order"}, "C3": {"lookup_order", "lookup_product", "lookup_destination"},
                "C5": set()}
    for r in g:
        annotation = review(r)
        lookups = {t["name"] for t in r["tools"] if not t.get("error") and t.get("kind") != "submission"}
        lookup_complete = required[r["family"]].issubset(lookups)
        groups[r["family"] + "/" + r["arm"]].append((r, annotation, lookup_complete))
        by_case[r["case"]][r["arm"]] = (r, annotation)
    result = {}
    for key, items in sorted(groups.items()):
        result[key] = {"n": len(items), "categories": dict(Counter(a["category"] for _, a, _ in items)),
                       "status": dict(Counter(r["status"] for r, _, _ in items)),
                       "required_lookup_set_observed": (sum(ok for _, _, ok in items) if not key.startswith("C5/") else None),
                       "median_model_seconds": statistics.median(r["model_seconds"] for r, _, _ in items)}
    comparisons = Counter()
    for pair in by_case.values():
        if set(pair) != {"G", "G+"}:
            continue
        a, aa = pair["G"]
        b, bb = pair["G+"]
        comparisons["matched"] += 1
        comparisons["identical_text_and_status"] += a["final_text"] == b["final_text"] and a["status"] == b["status"]
        delta = int(bb["category"] == "strict_complete") - int(aa["category"] == "strict_complete")
        comparisons[{1: "strict_win_Gplus", -1: "strict_loss_Gplus", 0: "strict_tie"}[delta]] += 1
    return {"generations": len(g), "distinct_historical_images": len({r["image_sha256"] for r in g}),
            "groups": result, "paired_Gplus_vs_G": dict(comparisons),
            "scope": "Post hoc conservative text review, not closed-loop success or independent test scenes."}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    rows = [json.loads(s) for s in Path(a.input).read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    with Path(a.output).open("x", encoding="utf-8") as out:
        json.dump(summarize(rows), out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
