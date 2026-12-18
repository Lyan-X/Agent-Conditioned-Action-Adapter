"""Candidate symbolic context tasks and sampled trajectory metrics.

These fixtures have no validated simulator layouts or learned-policy scores.
"""
import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random

from .context_runtime import canonical_json_hash

FAMILIES = tuple("C%d" % i for i in range(1, 9))
DEV_SEEDS = (2026121901, 2026121902, 2026121903, 2026121904)
TOOL_KEYS = {"lookup_order": "order_id", "lookup_product": "product_id",
             "lookup_destination": "destination_id", "lookup_rule": "rule_id",
             "lookup_route": "route_id"}


@dataclass(frozen=True)
class Goal:
    target: str
    destination: str
    height: tuple = ()
    avoid_xy: tuple = ()


def make_pair(family, seed):
    if family not in FAMILIES or seed not in DEV_SEEDS:
        raise ValueError("Only registered development fixtures are supported")
    rng = random.Random(seed)
    ids = [str(v) for v in rng.sample(range(100, 999), 8)]
    targets, destinations = ("red_cup", "blue_cup"), ("left_tray", "right_tray")
    scene = {"objects": list(targets), "destinations": list(destinations),
             "layout_seed": seed, "positions": [[round(rng.uniform(-0.3, 0.3), 4),
             round(rng.uniform(-0.3, 0.3), 4)] for _ in range(4)]}
    heights = ((0.12, 0.16), (0.22, 0.26))
    boxes = ((-0.18, -0.06, -0.1, 0.1), (0.06, 0.18, -0.1, 0.1))
    cases = []
    for v in (0, 1):
        tables = {name: {} for name in TOOL_KEYS}
        history = []
        final = "Execute the current task."
        goal = Goal(targets[v], destinations[0])
        if family == "C1":
            final = "Move the assigned cup to the assigned tray."
            tables["lookup_order"]["current"] = {"target": targets[v], "destination": destinations[0]}
        elif family == "C2":
            final = "Move the red cup to the assigned tray."
            goal = Goal(targets[0], destinations[v])
            tables["lookup_order"]["current"] = {"target": goal.target, "destination": goal.destination}
        elif family in ("C3", "C4"):
            tables["lookup_product"] = {ids[0]: {"target": targets[0]}, ids[1]: {"target": targets[1]}}
            tables["lookup_destination"] = {ids[2]: {"destination": destinations[0]},
                                             ids[3]: {"destination": destinations[1]}}
            goal = Goal(targets[v], destinations[v])
            if family == "C3":
                tables["lookup_order"]["current"] = {"product_id": ids[v], "destination_id": ids[2+v]}
            else:
                tables["lookup_order"]["current"] = {"rule_id": ids[4+v]}
                tables["lookup_rule"] = {ids[4+i]: {"product_id": ids[i], "destination_id": ids[2+i]}
                                         for i in (0, 1)}
        elif family == "C5":
            history = [{"role": "user", "text": "Move %s to %s." % (targets[v], destinations[0])},
                       {"role": "assistant", "text": "Acknowledged."}]
        elif family == "C6":
            goal = Goal(targets[v], destinations[1])
            history = [{"role": "user", "text": "Move %s to %s." % (targets[1-v], destinations[1])},
                       {"role": "assistant", "text": "Acknowledged."},
                       {"role": "user", "text": "Change the target to %s. Keep the destination." % targets[v]},
                       {"role": "assistant", "text": "Acknowledged."}]
        elif family == "C7":
            final = "Move the red cup to the left tray at the ordered carrying height."
            goal = Goal(targets[0], destinations[0], heights[v])
            tables["lookup_order"]["current"] = {"target": goal.target, "destination": goal.destination,
                                                 "height": list(goal.height)}
        elif family == "C8":
            goal = Goal(targets[0], destinations[0], (), boxes[v])
            history = [{"role": "user", "text": "Move red_cup to left_tray using route %s." % ("A", "B")[v]},
                       {"role": "assistant", "text": "Acknowledged."}]
            tables["lookup_route"] = {"A": {"avoid_xy": list(boxes[0])}, "B": {"avoid_xy": list(boxes[1])}}
        cases.append({"family": family, "seed": seed, "variant": v, "scene": scene,
                      "final_instruction": final, "history": history, "tables": tables,
                      "goal": asdict(goal)})
    return cases


def resolve(case):
    """Deterministic tool/history baseline with a complete ordered trace."""
    trace = []
    def call(name, key):
        result = case["tables"][name][key]
        trace.append({"name": name, "arguments": {TOOL_KEYS[name]: key}, "result": result})
        return result
    family = case["family"]
    if family in ("C1", "C2", "C7"):
        order = call("lookup_order", "current")
        return Goal(order["target"], order["destination"], tuple(order.get("height", ()))), trace
    if family in ("C3", "C4"):
        order = call("lookup_order", "current")
        fields = call("lookup_rule", order["rule_id"]) if family == "C4" else order
        target = call("lookup_product", fields["product_id"])["target"]
        dest = call("lookup_destination", fields["destination_id"])["destination"]
        return Goal(target, dest), trace
    if family in ("C5", "C6"):
        import re
        match = re.fullmatch(r"Move (\w+) to (\w+)\.", case["history"][0]["text"])
        if not match:
            raise ValueError("Invalid initial instruction")
        target, dest = match.groups()
        if family == "C6":
            update = re.fullmatch(r"Change the target to (\w+)\. Keep the destination\.", case["history"][2]["text"])
            if not update:
                raise ValueError("Invalid correction")
            target = update.group(1)
        return Goal(target, dest), trace
    if family == "C8":
        import re
        match = re.fullmatch(r"Move (\w+) to (\w+) using route ([AB])\.", case["history"][0]["text"])
        if not match:
            raise ValueError("Invalid route instruction")
        target, destination, route = match.groups()
        bounds = call("lookup_route", route)["avoid_xy"]
        return Goal(target, destination, (), tuple(bounds)), trace
    raise ValueError("Unknown family")


def score_trajectory(goal, samples, final):
    """Score sampled carrying positions and a separately observed stable placement.

    Sampling can miss between-frame violations. No simulator success is implied.
    """
    if not samples or any(len(p) != 3 or not all(math.isfinite(float(x)) for x in p) for p in samples):
        raise ValueError("Finite, nonempty carrying positions required")
    height = goal.get("height", ())
    avoid = goal.get("avoid_xy", ())
    height_ok = not height or all(height[0] <= p[2] <= height[1] for p in samples)
    route_ok = not avoid or all(not (avoid[0] <= p[0] <= avoid[1] and avoid[2] <= p[1] <= avoid[3])
                                for p in samples)
    target_ok = final.get("first_lift_target") == goal["target"]
    place_ok = (final.get("target") == goal["target"] and final.get("destination") == goal["destination"]
                and final.get("stable") is True)
    return {"target": target_ok, "placement": place_ok, "height": bool(height_ok),
            "route": bool(route_ok), "success": bool(target_ok and place_ok and height_ok and route_ok)}


def build():
    records = []
    for family in FAMILIES:
        for seed in DEV_SEEDS:
            pair = make_pair(family, seed)
            if pair[0]["scene"] != pair[1]["scene"] or pair[0]["final_instruction"] != pair[1]["final_instruction"]:
                raise ValueError("Unpaired visible inputs")
            if pair[0]["goal"] == pair[1]["goal"]:
                raise ValueError("Counterfactual goals must differ")
            for case in pair:
                goal, trace = resolve(case)
                if asdict(goal) != case["goal"]:
                    raise ValueError("Resolver and goal disagree")
                records.append(dict(case, reference_trace=trace))
    return {"schema": "goal03-symbolic-context-dev-v1", "status": "symbolic_only",
            "limitations": "No physical feasibility, rendering, independent holdout or policy validation.",
            "records": records, "records_sha256": canonical_json_hash(records)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    a = p.parse_args()
    with Path(a.output).open("x", encoding="utf8", newline="\n") as f:
        json.dump(build(), f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
