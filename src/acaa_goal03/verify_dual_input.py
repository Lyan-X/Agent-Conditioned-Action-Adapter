"""Recompute integrity and eligibility of the saved dual-input audit."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from acaa_goal03.paired_aligned_processor import build_inputs
from acaa_goal03.paired_dual_input_audit_v2 import BASE, ROOT, PLAN, protocol, read_json, read_rows
from acaa_goal03.paired_view_alignment import summarize as summarize_views
from acaa_goal03.paired_context_common import SEEDS, SKILLS, sha

RUN = BASE + "runs/g03_20261219_dual_input_002.jsonl"
REPLAY = BASE + "runs/g03_20261219_dual_replay_002.jsonl"
OLD = BASE + "runs/g03_20261219_paired_view_001.jsonl"
FAILED_REPLAY = BASE + "runs/g03_20261219_dual_replay_001.jsonl"
SUMMARY = BASE + "PAIRED_DUAL_INPUT_RESULTS_002.json"
REPLAY_SUMMARY = BASE + "PAIRED_DUAL_REPLAY_RESULTS_002.json"
PROCESSOR = BASE + "runs/g03_20261219_aligned_processor_001.jsonl"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(root=ROOT):
    plan, result, replay_result = (read_json(root / p) for p in (PLAN, SUMMARY, REPLAY_SUMMARY))
    require(plan == protocol(root), "Protocol changed")
    require(result["protocol_sha256"] == sha((root / PLAN).read_bytes()), "Protocol hash mismatch")
    require(result["output_sha256"] == sha((root / RUN).read_bytes()), "Input run hash mismatch")
    require(result["replay_sha256"] == replay_result["run_sha256"] == sha((root / REPLAY).read_bytes()),
            "Replay hash mismatch")
    replay, old, failed = (read_rows(root / p) for p in (REPLAY, OLD, FAILED_REPLAY))
    require(summarize_views(replay) == replay_result["counts"], "Replay summary mismatch")
    vkey = lambda r: (r["skill"], r["seed"], r["variant"])
    old = {vkey(r): r for r in old}
    replay = {vkey(r): r for r in replay}
    require(set(old) == set(replay) == {(s, n, v) for s in SKILLS for n in SEEDS for v in (0, 1)},
            "Replay membership mismatch")
    fields = ("restored_state_sha256", "stabilized_state_sha256", "official_primary_sha256",
              "official_proprio_sha256")
    exact = {}
    for s in SKILLS:
        for n in SEEDS:
            pair = [replay[s, n, v] for v in (0, 1)]
            require(all(r["status"] == "completed" and r["capture_reproduced"] for r in pair),
                    "Replay did not reproduce the primary observation")
            require(all(r[f] == old[s, n, r["variant"]][f] for r in pair for f in fields),
                    "Frozen primary or state differs")
            exact[s, n] = (all(r["official_wrist_sha256"] == old[s, n, r["variant"]]["official_wrist_sha256"]
                               for r in pair)
                           and pair[0]["official_wrist_sha256"] == pair[1]["official_wrist_sha256"])
    key = lambda r: tuple(r[k] for k in ("skill", "seed", "family", "variant", "arm"))
    inputs = {key(r): r for r in build_inputs(root)}
    processor = {key(r): r for r in read_rows(root / PROCESSOR)}
    rows = read_rows(root / RUN)
    seen, counts, pixels = set(), {}, {}
    for row in rows:
        k = key(row)
        require(k in inputs and k in processor and k not in seen, "Unexpected input")
        seen.add(k)
        r = replay[k[0], k[1], k[3]]
        require(row["text_sha256"] == sha(inputs[k]["text"].encode())
                and row["input_ids_sha256"] == processor[k]["token_ids_sha256"], "Text or tokens differ")
        require(row["primary_raw_sha256"] == r["official_primary_sha256"]
                and row["wrist_raw_sha256"] == r["official_wrist_sha256"]
                and row["proprio_raw_sha256"] == r["official_proprio_sha256"]
                and row["frozen_wrist_sha256"] == old[k[0], k[1], k[3]]["official_wrist_sha256"],
                "Observation identity differs")
        require(row["exact_pair"] == exact[k[:2]] and row["wrist_matches_frozen"] ==
                (row["wrist_raw_sha256"] == row["frozen_wrist_sha256"]), "Eligibility differs")
        require(row["pixel_shape"] == [1, 12, 224, 224] and len(row["token_audits"]) == 2
                and all(a["matches_untruncated_text"] for a in row["token_audits"]), "Invalid input shape")
        state = row["normalized_state"]
        require(len(state) == 8 and all(math.isfinite(x) and abs(x) <= 1.00001 for x in state),
                "Invalid normalized state")
        identity = (row["pixel_bfloat16_sha256"], row["normalized_proprio_sha256"])
        require(pixels.setdefault((k[0], k[1], k[3]), identity) == identity, "Input changed with text")
        counts.setdefault(k[-1], Counter())["processed"] += 1
        counts[k[-1]]["exact_pair" if exact[k[:2]] else "inexact_pair"] += 1
    require(seen == set(inputs) == set(processor) and {k: dict(v) for k, v in counts.items()} == result["counts"],
            "Incomplete matrix or count mismatch")
    require(sum(exact.values()) == result["exact_paired_scenes"], "Paired count differs")
    mismatches = [{"skill": k[0], "seed": k[1], "variant": k[2],
                   "frozen_wrist_sha256": old[k]["official_wrist_sha256"],
                   "replay_wrist_sha256": r["official_wrist_sha256"]}
                  for r in failed for k in (vkey(r),)
                  if r["official_wrist_sha256"] != old[k]["official_wrist_sha256"]]
    return {"scope": "Recomputed input records only; no model forward",
            "run_sha256": result["output_sha256"], "replay_sha256": result["replay_sha256"],
            "protocol_sha256": result["protocol_sha256"], "inputs": len(rows),
            "exact_paired_scenes": sum(exact.values()), "prior_failed_replay_wrist_mismatches": mismatches,
            "counts": {k: dict(v) for k, v in counts.items()}}


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--output")
    g.add_argument("--verify")
    a = p.parse_args()
    result = verify()
    if a.verify:
        require(result == read_json(Path(a.verify)), "Derived audit differs")
        print("Verified dual-input records")
    else:
        with Path(a.output).open("x", encoding="utf-8", newline="\n") as out:
            json.dump(result, out, indent=2, sort_keys=True)
            out.write("\n")


if __name__ == "__main__":
    main()
