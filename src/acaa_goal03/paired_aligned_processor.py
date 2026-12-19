"""Audit aligned S2 language through the pinned OpenVLA processor on CPU."""
import argparse
import base64
import io
import json
from pathlib import Path

from acaa_goal03 import paired_processor_audit as legacy
from acaa_goal03.paired_context_common import FAMILIES, SEEDS, SKILLS, context_fixture, sha
from acaa_goal03.paired_context_s2_aligned import make_plan, validate_bundle

ROOT = Path(__file__).resolve().parents[2]
BASE = "research/goal03_language/"
PLAN = BASE + "PAIRED_ALIGNED_S2_PROTOCOL_001.json"
RUN = BASE + "runs/g03_20261219_paired_aligned_readonly_004.jsonl"
PROTOCOL = BASE + "PAIRED_ALIGNED_PROCESSOR_PROTOCOL_001.json"
CODE = ("src/acaa_goal03/paired_aligned_processor.py",
        "src/acaa_goal03/paired_processor_audit.py", "src/acaa_goal03/oft_preprocess.py",
        "src/acaa_goal03/openvla_bridge.py", "src/acaa_goal03/paired_context_s2_aligned.py")
DATA = (PLAN, RUN, str(Path(RUN).with_suffix(".manifest.json")).replace("\\", "/"),
        str(Path(RUN).with_suffix(".receipt.json")).replace("\\", "/"),
        legacy.CONTROLS, legacy.LOCK, legacy.CAPTURE + "/capture.jsonl")


def protocol(root=ROOT):
    return {"schema": 1, "scope": "CPU aligned primary-view processor audit",
            "model_revision": legacy.REVISION, "oft_commit": legacy.OFT_COMMIT,
            "libero_commit": legacy.LIBERO_COMMIT, "expected_cases": 72, "expected_inputs": 432,
            "groups": ["U", "F", "T", "C", "G", "G+"],
            "data_sha256": {p: sha((root / p).read_bytes()) for p in DATA},
            "code_sha256_lf": {p: sha((root / p).read_text(encoding="utf-8-sig").encode()) for p in CODE},
            "limits": ["Primary view only; no wrist, proprioception or model forward",
                       "No robot success measurement"]}


def build_inputs(root=ROOT):
    plan, frames = make_plan(root)
    plan_bytes = (root / PLAN).read_bytes()
    if json.loads(plan_bytes) != plan:
        raise ValueError("Aligned frame protocol changed")
    bundle = {"protocol_sha256": sha(plan_bytes), "frames": frames}
    verified = validate_bundle(plan, bundle, plan_bytes)
    images = {k: io.BytesIO(base64.b64decode(v["png"], validate=True)) for k, v in verified.items()}
    controls = legacy.read_json(root / legacy.CONTROLS)["records"]
    controls = {tuple(r[k] for k in ("skill", "seed", "family", "variant")): r for r in controls}
    rows = legacy.read_rows(root / RUN)
    generated = {tuple(r[k] for k in ("skill", "seed", "family", "variant", "arm")): r
                 for r in rows[1:]}
    expected = {(s, n, f, v) for s in SKILLS for n in SEEDS for f in FAMILIES for v in (0, 1)}
    if (set(controls) != expected or len(controls) != 72 or len(generated) != len(rows)-1
            or set(generated) != {(*k, a) for k in expected for a in ("G", "G+")}):
        raise ValueError("Invalid aligned input membership")
    result = []
    for key in sorted(expected):
        skill, seed, family, variant = key
        _, reference, tools = context_fixture(skill, family, variant, seed)
        control, frame = controls[key], verified[skill, seed]
        if control["F"] != reference or control["T"] != reference or control["tool_trace"] != tools:
            raise ValueError("Control mismatch")
        for arm in ("U", "F", "T", "C", "G", "G+"):
            if arm in ("G", "G+"):
                row = generated[(*key, arm)]
                if (row["reference"] != reference or row["legal_lookups"] != tools
                        or row["image_sha256"] != frame["image_sha256"]):
                    raise ValueError("Generated context mismatch")
                text = row["final_text"] if row["status"] == "completed" else ""
            else:
                text = control[arm]
            result.append(dict(skill=skill, seed=seed, family=family, variant=variant, arm=arm,
                               text=text, image=images[skill, seed], image_sha256=frame["image_sha256"]))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prepare")
    p.add_argument("--execute", action="store_true")
    for name in ("protocol", "assets", "upstream", "libero", "cache-dir", "output", "summary"):
        p.add_argument("--" + name)
    a = p.parse_args()
    if a.prepare and not a.execute:
        with Path(a.prepare).open("x", encoding="utf-8", newline="\n") as out:
            json.dump(protocol(), out, indent=2, sort_keys=True)
            out.write("\n")
    elif a.execute and not a.prepare and all(getattr(a, n) for n in
            ("protocol", "assets", "upstream", "libero", "cache_dir", "output", "summary")):
        # Keep the original audited processor implementation and its checks unchanged.
        legacy.protocol, legacy.build_inputs = protocol, build_inputs
        legacy.execute(a)
    else:
        p.error("Use --prepare or --execute with all paths")


if __name__ == "__main__":
    main()
