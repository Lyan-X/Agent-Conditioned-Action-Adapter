"""Recompute the procedural reset audit without opening simulator assets."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def summarize(raw, protocol):
    record, plan = json.loads(raw), json.loads(protocol)
    if record["protocol_sha256"] != sha(protocol):
        raise ValueError("Protocol hash mismatch")
    if record["model_loaded"] or record["official_initial_states_opened"]:
        raise ValueError("Unexpected model or official state")
    expected = {(task, mode, repeat, variant) for task in plan["tasks"]
                for mode in plan["modes"] for repeat in range(plan["repeats"]) for variant in (0, 1)}
    rows = record["records"]
    keys = [(r["task"], r["mode"], r["repeat"], r["variant"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Missing or duplicate reset")
    groups = []
    for task in plan["tasks"]:
        for mode in plan["modes"]:
            group = [r for r in rows if r["task"] == task and r["mode"] == mode]
            groups.append({"task": task, "mode": mode, "count": len(group),
                "same_observation": len({json.dumps(r["observation"], sort_keys=True) for r in group}) == 1,
                "same_sim_state": len({r["sim_state"] for r in group}) == 1,
                "same_model_body_pos": len({r["model_body_pos"] for r in group}) == 1,
                "all_goals_initially_false": all(not any(r["goals"]) for r in group)})
    if groups != record["groups"]:
        raise ValueError("Group summary mismatch")
    fields = ("same_observation", "same_sim_state", "same_model_body_pos", "all_goals_initially_false")
    return {"scope": plan["scope"], "raw_sha256": sha(raw), "protocol_sha256": sha(protocol),
            "reset_count": len(rows), "group_count": len(groups),
            "matching_groups": {k: sum(g[k] for g in groups) for k in fields},
            "groups": groups, "native_pretrained_s1_episodes": 0,
            "official_initial_states_opened": False}


def main():
    p = argparse.ArgumentParser()
    for name in ("raw", "protocol", "output"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    result = summarize(Path(a.raw).read_bytes(), Path(a.protocol).read_bytes())
    with Path(a.output).open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
