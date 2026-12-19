"""Exploratory paired text outcomes, resampling shared procedural seeds."""
import argparse
import itertools
import json
from pathlib import Path

from acaa_goal03.paired_context_common import FAMILIES, SEEDS, SKILLS, context_fixture, sha
from acaa_goal03.paired_context_report import clean_trace, label_key, queue
from acaa_goal03.statistics import quantile

ROOT = Path(__file__).resolve().parents[2]
RUN = "research/goal03_language/runs/g03_20261219_paired_context_s2_001.jsonl"
LABELS = "research/goal03_language/PAIRED_CONTEXT_SEMANTICS.json"
PRIOR = "research/goal03_language/PAIRED_CONTEXT_RESULTS.json"


def summarize_blocks(blocks):
    """Each block is a shared seed, containing paired (G+, G) booleans."""
    if not 2 <= len(blocks) <= 6 or any(not b for b in blocks.values()):
        raise ValueError("Expected two to six nonempty seed blocks")
    ordered = [blocks[k] for k in sorted(blocks)]
    if len({len(b) for b in ordered}) != 1:
        raise ValueError("Unequal seed blocks require an explicit weighting plan")
    if any(type(x) is not bool for b in ordered for pair in b for x in pair):
        raise ValueError("Expected boolean outcomes")
    if any(len(pair) != 2 for b in ordered for pair in b):
        raise ValueError("Expected paired outcomes")
    per_seed = {}
    for k, block in sorted(blocks.items()):
        per_seed[str(k)] = {
            "n": len(block), "gplus": sum(a for a, _ in block),
            "g": sum(b for _, b in block),
            "wins": sum(a and not b for a, b in block),
            "losses": sum(b and not a for a, b in block),
        }
        per_seed[str(k)]["difference"] = (per_seed[str(k)]["gplus"] -
                                            per_seed[str(k)]["g"]) / len(block)
    differences = [v["difference"] for v in per_seed.values()]
    n = sum(map(len, ordered))
    draws = [sum(differences[i] for i in ix) / len(ordered)
             for ix in itertools.product(range(len(ordered)), repeat=len(ordered))]
    return {
        "n": n, "seed_blocks": len(ordered),
        "gplus": sum(a for block in ordered for a, _ in block),
        "g": sum(b for block in ordered for _, b in block),
        "wins": sum(v["wins"] for v in per_seed.values()),
        "losses": sum(v["losses"] for v in per_seed.values()),
        "ties": sum(v["n"] - v["wins"] - v["losses"] for v in per_seed.values()),
        "mean_difference": sum(differences) / len(differences),
        "empirical_cluster_bootstrap_95": [quantile(draws, .025), quantile(draws, .975)],
        "ordered_bootstrap_draws": len(draws),
        "leave_one_seed_out": {
            k: sum(v["difference"] for kk, v in per_seed.items() if kk != k) / (len(per_seed) - 1)
            for k in per_seed
        },
        "per_seed": per_seed,
    }


def build(root=ROOT):
    raw = (root / RUN).read_bytes()
    labels_raw = (root / LABELS).read_bytes()
    prior_raw = (root / PRIOR).read_bytes()
    labels = json.loads(labels_raw)
    prior = json.loads(prior_raw)
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if labels["source_sha256"] != sha(raw) or prior["s2_sha256"] != sha(raw):
        raise ValueError("Source hash mismatch")
    if prior["review_sha256"] != sha(labels_raw) or set(labels["items"]) != set(queue(rows)):
        raise ValueError("Review identity mismatch")
    outcomes, images = {}, {}
    for row in rows[1:]:
        skill, seed, family, variant, arm = (row[k] for k in ("skill", "seed", "family", "variant", "arm"))
        k = skill, seed, family, variant, arm
        if k in outcomes:
            raise ValueError("Duplicate output")
        _, reference, expected = context_fixture(skill, family, variant, seed)
        if row["reference"] != reference or row["legal_lookups"] != expected:
            raise ValueError("Context mismatch")
        image_key = skill, seed
        if images.setdefault(image_key, row["image_sha256"]) != row["image_sha256"]:
            raise ValueError("Image mismatch")
        label = labels["items"][label_key(row)]["label"]
        if label not in ("P", "A", "F"):
            raise ValueError("Invalid semantic label")
        complete, clean = label == "P", clean_trace(row, expected)
        outcomes[k] = {"complete": complete, "clean": clean, "complete_and_clean": complete and clean}
    expected_keys = set(itertools.product(SKILLS, SEEDS, FAMILIES, (0, 1), ("G", "G+")))
    if set(outcomes) != expected_keys:
        raise ValueError("Incomplete or unexpected matrix")
    for arm in ("G", "G+"):
        selected = [v for k, v in outcomes.items() if k[-1] == arm]
        counts = prior["s2"][arm]
        if (sum(v["complete"] for v in selected) != counts["semantic:P"]
                or sum(v["clean"] for v in selected) != counts["clean_trace"]
                or sum(v["complete_and_clean"] for v in selected) != counts["complete_and_clean"]):
            raise ValueError("Prior totals differ")
    results = {}
    for metric in ("complete", "clean", "complete_and_clean"):
        single, paired = {s: [] for s in SEEDS}, {s: [] for s in SEEDS}
        for skill, seed, family in itertools.product(SKILLS, SEEDS, FAMILIES):
            by_variant = []
            for variant in (0, 1):
                pair = tuple(outcomes[skill, seed, family, variant, arm][metric] for arm in ("G+", "G"))
                single[seed].append(pair)
                by_variant.append(pair)
            paired[seed].append(tuple(all(p[i] for p in by_variant) for i in (0, 1)))
        results[metric] = {"individual_outputs": summarize_blocks(single),
                           "both_variants": summarize_blocks(paired)}
    return {
        "scope": "Exploratory G+ minus G text/tool outcomes; no S1 execution.",
        "method": "Equal weight per shared procedural seed, skill and family. Exact enumeration of the empirical seed-block bootstrap, using percentile interpolation.",
        "limitations": [
            "Four reused procedural seeds and repeated templates; intervals are descriptive and can be unstable.",
            "All skills, families and variants sharing a seed are resampled together.",
            "Text labels were reviewed after observing outputs. No independent held-out or robot success inference.",
        ],
        "source_sha256": {RUN: sha(raw), LABELS: sha(labels_raw), PRIOR: sha(prior_raw)},
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output")
    group.add_argument("--verify")
    args = parser.parse_args()
    result = build()
    if args.verify:
        if json.loads(Path(args.verify).read_text(encoding="utf-8")) != result:
            raise ValueError("Derived report differs")
        print("Verified shared-seed paired text analysis")
    else:
        with Path(args.output).open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, indent=2, sort_keys=True)
            stream.write("\n")


if __name__ == "__main__":
    main()
