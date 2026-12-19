"""Verify manually reviewed text labels against the unmodified raw run."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify(run, review):
    raw = run.read_bytes()
    manifest = json.loads(review.read_bytes())
    if sha(raw) != manifest["run_sha256"]:
        raise ValueError("Changed run")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    generated = {(r["case"], r["arm"]): r for r in rows if r.get("record_type") == "generation"}
    labels = {(r["case"], r["arm"]): r for r in manifest["labels"]}
    if len(labels) != len(manifest["labels"]) or set(labels) != set(generated) or len(labels) != 48:
        raise ValueError("Missing or duplicate review labels")
    for key, label in labels.items():
        row = generated[key]
        if sha(row["final_text"].encode()) != label["text_sha256"] or row["reference_target"] != label["reference_target"]:
            raise ValueError("Review does not match raw text")
        if label["target"] not in ("correct", "incorrect", "ambiguous") or label["destination"] not in ("correct", "incorrect", "ambiguous"):
            raise ValueError("Invalid judgment")
        if label["update"] not in ("correct", "incorrect", "ambiguous", "not_applicable"):
            raise ValueError("Invalid update judgment")
    def correct(label):
        return label["target"] == label["destination"] == "correct" and label["update"] in ("correct", "not_applicable")
    groups = []
    for family in ("all", "C1", "C3", "C5"):
        for arm in ("G", "G+"):
            keys = [k for k,r in generated.items() if k[1] == arm and (family == "all" or r["family"] == family)]
            groups.append({"family":family, "arm":arm, "n":len(keys), "complete":sum(correct(labels[k]) for k in keys),
                "target_counts":dict(Counter(labels[k]["target"] for k in keys)),
                "destination_counts":dict(Counter(labels[k]["destination"] for k in keys)),
                "update_counts":dict(Counter(labels[k]["update"] for k in keys)),
                "physical_pair_valid_complete":sum(correct(labels[k]) for k in keys if generated[k]["physical_pair_valid"]),
                "physical_pair_valid_n":sum(generated[k]["physical_pair_valid"] for k in keys)})
    pairs = []
    for family in ("all", "C1", "C3", "C5"):
        cases = sorted({k[0] for k, r in generated.items() if family == "all" or r["family"] == family})
        joint = Counter((int(correct(labels[c,"G"])), int(correct(labels[c,"G+"]))) for c in cases)
        pairs.append({"family":family, "n":len(cases), "G_Gplus_counts":{str(k):v for k,v in sorted(joint.items())}})
    return {"run_sha256":sha(raw), "review_sha256":sha(review.read_bytes()), "review_type":manifest["review_type"],
            "groups":groups, "paired":pairs,
            "limits":"Manual text judgments against specified targets only. No physical success or independent S1 trials."}


def main():
    p=argparse.ArgumentParser()
    for name in ("run","review","output"):
        p.add_argument("--"+name, required=True, type=Path)
    a=p.parse_args()
    result=verify(a.run,a.review)
    with a.output.open("x",encoding="utf8",newline="\n") as f:
        json.dump(result,f,indent=2,sort_keys=True); f.write("\n")
    print("Verified 48 text judgments")


if __name__ == "__main__":
    main()
