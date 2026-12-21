"""Audit the post-hoc canonical-prompt baseline against matched development runs."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

from . import context_analysis as ca, fast_rua, oft_checkpoint_audit, openvla_bridge
from .context_runtime import canonical_json_hash
from .development_context import validate_development_manifest
from .libero_cases import make_case


def read(directory, kind):
    base = Path(directory) / "runs" / ("canonical_001_" + kind.upper())
    packed = base.with_suffix(".jsonl.gz").read_bytes()
    meta = json.loads(base.with_suffix(".manifest.json").read_text(encoding="utf8"))
    raw = gzip.decompress(packed)
    rows = [json.loads(line) for line in raw.decode("utf8").splitlines() if line.strip()]
    if (meta["gzip_sha256"] != hashlib.sha256(packed).hexdigest()
            or meta["public_jsonl_sha256"] != hashlib.sha256(raw).hexdigest()
            or meta["rows"] != len(rows) or meta["scope"] != "development_" + kind):
        raise ValueError("Canonical evidence checksum mismatch")
    return rows, meta


def analyze(directory):
    directory = Path(directory)
    load = lambda name: json.loads((directory / name).read_text(encoding="utf8"))
    manifest, registry, exclusions = (load(n) for n in (
        "DEVELOPMENT_001_MANIFEST.json", "candidate_registry.json", "DEVELOPMENT_001_EXCLUSIONS.json"))
    layouts = validate_development_manifest(manifest, registry, exclusions=exclusions)
    by_layout = {"libero_spatial_t%d_s%d" % (r["task_id"], r["state_id"]): r for r in layouts}
    keys = {(layout, family, v) for layout in by_layout for family in ("C1", "C3", "C5") for v in (0, 1)}
    s2, m2 = read(directory, "s2")
    s1, m1 = read(directory, "s1")
    old2, _ = ca.evidence(directory, "S2")
    old1, _ = ca.evidence(directory, "G+")
    if (s2[0].get("tool_scaffold") != "prompt_guided_canonical"
            or s2[0].get("model_revision") != fast_rua.MODEL_REVISION
            or s2[0].get("model_sha256") != fast_rua.MODEL_SHA256
            or s2[0].get("manifest_sha256") != canonical_json_hash(manifest)
            or s1[0].get("model_revision") != oft_checkpoint_audit.REVISION
            or s1[0].get("source") != openvla_bridge.OFT_COMMIT
            or s1[0].get("transformers_source") != openvla_bridge.TRANSFORMERS_COMMIT
            or s1[0].get("libero_source") != openvla_bridge.LIBERO_COMMIT
            or s1[0].get("arm") != "G+"):
        raise ValueError("Unexpected canonical session identity")
    key = lambda r: (r["layout"], r["family"], r["variant"])
    g = {key(r): r for r in s2[1:]}
    e = {key(r): r for r in s1[1:]}
    oldg = {key(r): r for r in old2[1:] if r.get("arm") == "G+"}
    olde = {key(r): r for r in old1[1:]}
    if (len(s2) != len(keys)+1 or len(s1) != len(keys)+1 or
            any(set(d) != keys for d in (g, e, oldg, olde))):
        raise ValueError("Incomplete paired canonical schedule")
    counts, groups, records = Counter(), defaultdict(Counter), []
    outcomes, baseline = {}, {}
    for k in sorted(keys):
        layout, family, variant = k
        ref, gen, ep = by_layout[layout], g[k], e[k]
        case = make_case(ref["task_id"], ref["state_id"], family, variant)
        alt = make_case(ref["task_id"], ref["state_id"], family, 1-variant).expected_target
        text = gen["final_text"] if gen["status"] == "completed" else ""
        if (gen.get("arm") != "G+" or ep.get("arm") != "G+" or
                gen.get("image_sha256") != ref["s2_image_sha256"] or
                (ep.get("text") or "") != text or
                ep.get("first_observation_sha256") not in (None, ref["initial_observation_sha256"]) or
                any(ep.get(f) != ref[f] for f in ("initial_state_sha256", "initial_observation_sha256",
                    "initial_relations_sha256", "initial_relation_audit"))):
            raise ValueError("Canonical input provenance mismatch")
        label = ca.language_screen(text, case, alt)
        calls, linked = ca.tool_screen(gen, case)
        success = ep.get("status") == "completed" and ep.get("success") is True
        outcomes[k], baseline[k] = success, olde[k].get("status") == "completed" and olde[k].get("success") is True
        for counter in (counts, groups[family]):
            counter["attempts"] += 1
            counter["success"] += success
            counter["language_" + label] += 1
            counter["linked_tool_trace"] += linked
            counter["joint_complete"] += linked and label == "complete"
            counter["status_" + gen["status"]] += 1
            counter["failure_" + str(ep.get("failure") or "none")] += 1
            counter["token_mismatches"] += sum(c.get("matches_untruncated_text") is not True
                                                for c in ep.get("processor_calls", []))
            counter.update({"tool_" + name: v for name, v in calls.items()})
        records.append({"layout": layout, "family": family, "variant": variant, "text": text,
                        "language": label, "linked_tool_trace": linked, "success": success,
                        "failure": ep.get("failure"), "baseline_gplus_success": baseline[k],
                        "baseline_gplus_text": oldg[k].get("final_text")})
    paired = defaultdict(list)
    for (layout, family, _), value in outcomes.items():
        paired[layout, family].append(value)
    counts["paired_manipulation_pairs"] = len(paired)
    counts["paired_manipulation_success"] = sum(all(v) for v in paired.values())
    return {"scope": "Post-hoc preferred-grammar prompt on exposed development layouts",
            "source_sha256": {"s2": m2["source_sha256"], "s1": m1["source_sha256"]},
            "counts": dict(counts), "families": {k: dict(v) for k,v in groups.items()},
            "gplus_to_gc": ca.paired_difference(baseline, outcomes), "records": records,
            "limits": ["One checkpoint and four shared layouts. Bootstrap intervals are descriptive.",
                       "The prompt was designed after observing development failures.",
                       "The language screen is literal and post-hoc. No hidden-state comparison is included."]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory")
    p.add_argument("output")
    a = p.parse_args()
    result = analyze(a.directory)
    with Path(a.output).open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(result["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
