"""Summarize exported paired runs and estimate matched risk differences."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from stage2_compare import DESCRIPTORS, compare, values
from stage2_statistics import bootstrap, wilson_interval


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(root):
    index = json.loads((root / "index.json").read_text())
    if digest(root / "records.jsonl") != index["records_sha256"]:
        raise ValueError("Export checksum mismatch")
    runs = {name: {} for name, item in index["runs"].items() if item["kind"] == "episodes"}
    for line in (root / "records.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["run_id"] in runs:
            runs[row["run_id"]].setdefault("rows", []).append(row["record"])
    groups = defaultdict(dict)
    for name, entry in runs.items():
        report = index["runs"][name]["report"]
        run = report["run"]
        mode = run["mode"]
        if name.endswith("_stage1_latent_last"):
            mode = "stage1_latent_last"
        task, variant, guard, seed = run["task"], run.get("variant", "clean"), run["guard"], str(report["seed"])
        paired = defaultdict(dict)
        for row in entry["rows"]:
            key = (row["initial"], row["family"])
            if row["descriptor"] in paired[key]:
                raise ValueError("Duplicate assignment")
            paired[key][row["descriptor"]] = row
        paired = {k: v for k, v in paired.items() if set(v) == DESCRIPTORS}
        key = (task, variant, guard, mode)
        if seed in groups[key]:
            raise ValueError("Duplicate method seed in group")
        groups[key][seed] = paired
    return groups


def summarize(groups):
    result = []
    for (task, variant, guard, mode), seeds in sorted(groups.items()):
        families = sorted({f for pairs in seeds.values() for _, f in pairs})
        for family in families:
            available = [{i for i, f in pairs if f == family} for pairs in seeds.values()]
            scenes = sorted(set.intersection(*available))
            if not scenes:
                continue
            names = sorted(seeds, key=int)
            arrays = np.array([[values(seeds[s][(i, family)]) for i in scenes] for s in names])
            metrics = {}
            for k, metric in enumerate(("paired_success", "episode_success", "correct_first_lift",
                    "wrong_first_lift", "no_first_lift", "approached", "transported",
                    "released_after_transport")):
                x = arrays[:, :, k]
                denominator = len(scenes) if metric == "paired_success" else 2 * len(scenes)
                metrics[metric] = {"mean": float(x.mean()),
                    "seed_sd": float(x.mean(1).std(ddof=1)) if len(names) > 1 else None,
                    "ci95_crossed_bootstrap": bootstrap(x),
                    "per_seed": {s: float(x[j].mean()) for j, s in enumerate(names)},
                    "raw_per_seed": {s: {"numerator": int(round(x[j].sum() * (1 if metric == "paired_success" else 2))),
                                         "denominator": denominator} for j, s in enumerate(names)}}
                if metric == "paired_success":
                    metrics[metric]["ci95_wilson_per_seed"] = {
                        s: wilson_interval(int(round(x[j].sum())), denominator) for j, s in enumerate(names)}
            result.append({"task": task, "variant": variant, "guard": guard, "mode": mode, "family": family,
                "seeds": names, "scenes": scenes, "pairs_per_seed": len(scenes),
                "excluded_noncommon_pairs": [len(v - set(scenes)) for v in available], "metrics": metrics})
    return result


def differences(groups):
    result = []
    comparisons = (("latent_invariant", "latent_plain"), ("latent_invariant", "pretrained_text"),
        ("latent_invariant", "stage1_latent"), ("latent_invariant", "stage1_text"),
        ("latent_invariant", "stage1_structured"), ("oracle_identity", "oracle_pixel"),
        ("oracle_pixel", "oracle_position"), ("oracle_position", "oracle_waypoint"),
        ("anchored_tool", "latent_invariant"), ("anchored_tool", "latent_plain"),
        ("anchored_tool", "pretrained_text"), ("anchored_tool", "stage1_structured"),
        ("anchored_tool", "replica_latent"), ("anchored_tool", "replica_text"),
        ("anchored_tool", "replica_structured"), ("latent_invariant", "replica_latent"),
        ("latent_invariant", "replica_text"), ("latent_invariant", "replica_structured"),
        ("anchored_tool", "anchored_tool_clean"), ("anchored_tool", "anchored_tool_last"),
        ("anchored_tool_last", "anchored_final_last"), ("relative_anchored", "anchored_tool"),
        ("relative_oracle", "oracle_position"))
    def side(mode, values, selected=None):
        if mode.startswith("stage1_") or mode == "current_only":
            if len(values) != 1:
                raise ValueError("Fixed reference has multiple seeds")
            return {"fixed": next(iter(values.values()))}
        if mode.startswith("oracle_") and len(values) == 1:
            return {"fixed": next(iter(values.values()))}
        return {s: v for s, v in values.items() if selected is None or s in selected}
    for (task, variant, guard, left), l in sorted(groups.items()):
        for m1, right in comparisons:
            if m1 != left or (task, variant, guard, right) not in groups:
                continue
            r = groups[(task, variant, guard, right)]
            if left.startswith("oracle_") and right.startswith("oracle_"):
                common = set(l) & set(r)
                if not common:
                    continue
                ls, rs = ({s: v for s, v in group.items() if s in common} for group in (l, r))
            else:
                ls, rs = side(left, l), side(right, r)
            if "fixed" not in ls and "fixed" not in rs:
                common = set(ls) & set(rs)
                ls, rs = ({s: v for s, v in side.items() if s in common} for side in (ls, rs))
            if not ls or not rs:
                continue
            result.append({"task": task, "variant": variant, "guard": guard,
                "left": left, "right": right, "results": compare(ls, rs)})
        clean_key = (task, "clean", guard, left)
        if variant != "clean" and left.startswith(("latent_", "anchored_", "relative_")) and clean_key in groups:
            r = groups[clean_key]
            common = set(l) & set(r)
            if common:
                result.append({"task": task, "variant": variant, "guard": guard,
                    "left": left + " perturbed", "right": left + " clean",
                    "results": compare(side(left, l, common), side(left, r, common))})
        guarded = (task, variant, True, left)
        if not guard and guarded in groups:
            r = groups[guarded]
            common = set(l) & set(r)
            if common:
                result.append({"task": task, "variant": variant, "guard": "no guard minus guard",
                    "left": left + " no guard", "right": left + " guard",
                    "results": compare(side(left, l, common), side(left, r, common))})
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--export", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    groups = load(a.export)
    report = {"bootstrap_repeats": 5000, "effect": "paired risk difference, left minus right",
              "summaries": summarize(groups), "comparisons": differences(groups)}
    with a.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("summarized", len(groups), "method groups")


if __name__ == "__main__":
    main()
