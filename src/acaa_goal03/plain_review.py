"""Compare plain supplied-context text to the earlier interactive language pilot."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics

from acaa_goal03.s2_review import review


def load(path):
    data = Path(path).read_bytes()
    rows = [json.loads(s) for s in data.decode("utf-8-sig").splitlines() if s.strip()]
    return data, [r for r in rows if r.get("record_type") == "generation"]


def key(row):
    return row["case"], row["image_sha256"]


def summarize(plain, interactive):
    prior = {}
    for row in interactive:
        if row["family"] not in ("C1", "C3"):
            continue
        k = key(row) + (row["arm"],)
        if k in prior:
            raise ValueError("Duplicate interactive key")
        prior[k] = row
    groups, contrasts = defaultdict(Counter), defaultdict(Counter)
    seen = set()
    for row in plain:
        arm = row["arm"]
        if arm not in ("P", "P+"):
            raise ValueError("Unknown plain arm")
        k = key(row) + (arm,)
        if k in seen:
            raise ValueError("Duplicate plain key")
        seen.add(k)
        annotation = review(row)
        group = row["family"] + "/" + arm
        groups[group]["n"] += 1
        for field, value in annotation.items():
            groups[group][field + "_" + value] += 1
        other = prior.get(key(row) + ({"P": "G", "P+": "G+"}[arm],))
        if other is None:
            raise ValueError("Missing matched interactive record")
        a, b = annotation["category"] == "strict_complete", review(other)["category"] == "strict_complete"
        contrasts[group]["pairs"] += 1
        contrasts[group]["wins" if a and not b else "losses" if b and not a else "ties"] += 1
    if len(seen) != len(prior):
        raise ValueError("Incomplete matched matrix")
    return {"scope": "Post hoc semantic review on four repeated historical images. "
                     "Plain text changes prompt and response contract. No physical outcomes.",
            "groups": {k: dict(v) for k, v in sorted(groups.items())},
            "plain_vs_interactive": {k: dict(v) for k, v in sorted(contrasts.items())}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plain", required=True)
    p.add_argument("--interactive", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    pb, plain = load(a.plain)
    ib, interactive = load(a.interactive)
    result = summarize(plain, interactive)
    result["input_sha256"] = {"plain": hashlib.sha256(pb).hexdigest(),
                               "interactive": hashlib.sha256(ib).hexdigest()}
    result["model_seconds"] = sum(r["model_seconds"] for r in plain)
    result["median_model_seconds"] = statistics.median(r["model_seconds"] for r in plain)
    with Path(a.output).open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, sort_keys=True)
        out.write("\n")


if __name__ == "__main__":
    main()
