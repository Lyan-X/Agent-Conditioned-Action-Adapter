"""Validate and summarize preregistered factorial S2 outputs and reviewed labels."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from acaa_goal03.benchmark import structured_trace
from acaa_goal03.factorial_s2 import clean_trace, make_factorial_case

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "research/goal03_language/FACTORIAL_S2_PROTOCOL.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def cell_key(seed, target, destination, arm):
    return f"{seed}:{target}:{destination}:{arm}"


def validate(raw, protocol):
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    if not rows or rows[0].get("record_type") != "session":
        raise ValueError("Missing session")
    session = rows[0]
    if (session.get("protocol_sha256") != sha(PROTOCOL.read_bytes())
            or session.get("model_revision") != protocol["model_revision"]
            or session.get("model_sha256") != protocol["model_sha256"]):
        raise ValueError("Session does not match protocol")
    expected = {cell_key(s,t,d,a) for s in protocol["seeds"] for t in (0,1)
                for d in (0,1) for a in ("G","G+")}
    result = {}
    for row in rows[1:]:
        key = cell_key(row["seed"],row["target_index"],row["destination_index"],row["arm"])
        if key not in expected or key in result:
            raise ValueError("Duplicate or unexpected cell")
        case = make_factorial_case(row["seed"],row["target_index"],row["destination_index"])
        target, dest, trace = structured_trace(case)
        if (row["case"] != case.key or row["reference_target"] != target
                or row["reference_destination"] != dest or row["legal_lookups"] != trace
                or row["image_sha256"] != protocol["image_sha256"][str(row["seed"])]
                or row["clean_trace"] != clean_trace(row, case)):
            raise ValueError("Cell evidence mismatch: " + key)
        result[key] = row
    if set(result) != expected:
        raise ValueError("Incomplete generation set")
    return session, result


def aggregate(cells, labels, seeds):
    if set(labels) != set(cells) or any(x["label"] not in ("P","A","F") for x in labels.values()):
        raise ValueError("Incomplete or invalid semantic review")
    result = {}
    for arm in ("G","G+"):
        keys = [cell_key(s,t,d,arm) for s in seeds for t in (0,1) for d in (0,1)]
        counts = Counter(labels[k]["label"] for k in keys)
        clean = sum(cells[k]["clean_trace"] for k in keys)
        both = sum(cells[k]["clean_trace"] and labels[k]["label"] == "P" for k in keys)
        target_pairs = [[cell_key(s,t,d,arm) for t in (0,1)] for s in seeds for d in (0,1)]
        dest_pairs = [[cell_key(s,t,d,arm) for d in (0,1)] for s in seeds for t in (0,1)]
        full = [[cell_key(s,t,d,arm) for t in (0,1) for d in (0,1)] for s in seeds]
        def passes(groups):
            return sum(all(labels[k]["label"] == "P" for k in group) for group in groups)
        result[arm] = {"total":len(keys),"semantic":dict(counts),"clean_trace":clean,
                       "complete_and_clean":both,"target_pairs_complete":passes(target_pairs),
                       "target_pairs_total":len(target_pairs),"destination_pairs_complete":passes(dest_pairs),
                       "destination_pairs_total":len(dest_pairs),"four_cell_frames_complete":passes(full),
                       "frames_total":len(full),
                       "model_seconds":sum(cells[k]["model_seconds"] for k in keys),
                       "tool_seconds":sum(cells[k]["tool_seconds"] for k in keys),
                       "status":dict(Counter(cells[k]["status"] for k in keys))}
    transition = Counter((labels[cell_key(s,t,d,"G")]["label"] == "P",
                          labels[cell_key(s,t,d,"G+")]["label"] == "P")
                         for s in seeds for t in (0,1) for d in (0,1))
    return {"arms":result,"paired_completeness_transitions":
            {"G_false_Gplus_false":transition[False,False],"G_false_Gplus_true":transition[False,True],
             "G_true_Gplus_false":transition[True,False],"G_true_Gplus_true":transition[True,True]}}


def main():
    p=argparse.ArgumentParser()
    for name in ("raw","labels","output"):
        p.add_argument("--"+name,required=True)
    a=p.parse_args()
    raw=Path(a.raw).read_bytes()
    protocol=json.loads(PROTOCOL.read_text(encoding="utf-8"))
    session,cells=validate(raw,protocol)
    review=json.loads(Path(a.labels).read_text(encoding="utf-8"))
    if review["raw_sha256"] != sha(raw) or review["protocol_sha256"] != sha(PROTOCOL.read_bytes()):
        raise ValueError("Review does not match raw evidence")
    result=aggregate(cells,review["cells"],protocol["seeds"])
    result.update(raw_sha256=sha(raw),protocol_sha256=sha(PROTOCOL.read_bytes()),
                  review_sha256=sha(Path(a.labels).read_bytes()),scope="fixed-frame S2 language only",
                  load_seconds=session["load_seconds"])
    with Path(a.output).open("x",encoding="utf-8",newline="\n") as f:
        json.dump(result,f,indent=2,sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
