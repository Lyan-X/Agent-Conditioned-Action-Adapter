"""Verify all corrected drawer episodes against the frozen layout evidence."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from acaa_goal03.drawer_layout_replay import EVIDENCE, REPLAY_PROTOCOL, OFFSETS, verify, sha


def aggregate(episodes, geometry):
    expected={(i,v) for i in range(len(OFFSETS)) for v in (0,1)}
    keys=[(r["layout"],r["variant"]) for r in episodes]
    if len(keys)!=len(set(keys)) or set(keys)!=expected:
        raise ValueError("Missing or duplicate episodes")
    for r in episodes:
        if r["state_sha256"]!=geometry[r["layout"]]["state_sha256"]:
            raise ValueError("State differs from frozen layout")
        if r.get("success"):
            goals=r.get("final_goals")
            if (r.get("status")!="completed" or not goals or not goals[r["variant"]]
                    or goals[1-r["variant"]] or r.get("termination")!="completed_phases"):
                raise ValueError("Success predicate mismatch")
    layouts={}
    for i,offset in enumerate(OFFSETS):
        rows=[r for r in episodes if r["layout"]==i]
        layouts[str(i)]={"offset_m":list(offset),"successes":sum(r.get("success") is True for r in rows),
                        "episodes":len(rows),
                        "failures":dict(Counter(r.get("termination",r.get("error_type",r["status"]))
                                                for r in rows if not r.get("success")))}
    return {"layouts":layouts,"episodes":len(episodes),
            "successful_episodes":sum(r.get("success") is True for r in episodes),
            "successful_pairs":sum(r["successes"]==2 for r in layouts.values()),
            "execution_errors":sum(r["status"]=="error" for r in episodes)}


def summarize(raw):
    verify()
    rows=[json.loads(s) for s in raw.decode("utf-8").splitlines()]
    if not rows or rows[0].get("type")!="session" or rows[-1].get("type")!="end":
        raise ValueError("Incomplete run")
    if rows[0]["protocol_sha256"]!=sha(REPLAY_PROTOCOL.read_bytes()):
        raise ValueError("Protocol mismatch")
    original=[json.loads(s) for s in (EVIDENCE/"records.jsonl").read_text(encoding="utf-8").splitlines()]
    geometry={r["layout"]:r for r in original if r["type"]=="geometry"}
    result=aggregate([r for r in rows if r["type"]=="episode"],geometry)
    result.update(raw_sha256=sha(raw),protocol_sha256=sha(REPLAY_PROTOCOL.read_bytes()),
                  scope="privileged CPU control, translated drawer layouts",
                  formal_holdout_verified=False)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--raw",required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    result=summarize(Path(a.raw).read_bytes())
    with Path(a.output).open("x",encoding="utf-8",newline="\n") as f:
        json.dump(result,f,indent=2,sort_keys=True)
        f.write("\n")


if __name__=="__main__":
    main()
