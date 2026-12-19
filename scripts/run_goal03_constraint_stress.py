"""Run and analyze a fixed, development-only symbolic constraint stress test."""
import argparse
import base64
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from acaa_goal03.constraint_stress import make_cases
from acaa_goal03 import context_constraint_s2 as constraint
from acaa_goal03.context_runtime import canonical_json_hash
from acaa_goal03.context_suite import resolve

PROTOCOL = ROOT / "research/goal03_language/CONSTRAINT_STRESS_PROTOCOL_001.json"
BASE = ROOT / "scripts/run_goal03_constraint_s2_v3.py"
REVIEW_RUNNER = ROOT / "scripts/run_goal03_constraint_review.py"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalized(name):
    return sha((ROOT / name).read_bytes().replace(b"\r\n", b"\n"))


def locked():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8-sig"))
    for name, expected in protocol["source_sha256_lf"].items():
        if normalized(name) != expected:
            raise ValueError("Changed source: " + name)
    cases = make_cases()
    if len(cases) != 16 or canonical_json_hash(cases) != protocol["payload_sha256"]:
        raise ValueError("Changed stress population")
    for case in cases:
        goal, _ = resolve(case)
        if (goal.target, goal.destination, list(goal.height), list(goal.avoid_xy)) != (
                case["goal"]["target"], case["goal"]["destination"], case["goal"]["height"], case["goal"]["avoid_xy"]):
            raise ValueError("Inconsistent symbolic label")
    return protocol, cases


def remote_bundle(cases):
    source = base64.b64decode(runpy.run_path(str(BASE))["bundle"]()[0])
    ending = b"module.main()\n"
    if not source.endswith(ending):
        raise ValueError("Unexpected base bundle")
    review = runpy.run_path(str(REVIEW_RUNNER))
    module = base64.b64encode((ROOT / "src/acaa_goal03/constraint_stress.py").read_bytes()).decode()
    config = base64.b64encode(json.dumps({"cases": cases, "system": review["SYSTEM"],
                                         "review": review["REVIEW"]}).encode()).decode()
    suffix = """
stress = types.ModuleType('acaa_goal03.constraint_stress')
stress.__package__ = 'acaa_goal03'
sys.modules['acaa_goal03.constraint_stress'] = stress
exec(compile(base64.b64decode(%r), '<goal03-stress>', 'exec'), stress.__dict__)
config = __import__('json').loads(base64.b64decode(%r))
stress.CASES, stress.SYSTEM, stress.REVIEW = config['cases'], config['system'], config['review']
sys.modules['acaa_goal03.constraint_runtime_memory'].install()
stress.main()
""" % (module, config)
    return base64.b64encode(source[:-len(ending)] + suffix.encode())


def analyze(path, out, cases):
    rows = [json.loads(s) for s in Path(path).read_text(encoding="utf8").splitlines() if s.strip()]
    if not rows or rows[0].get("record_type") != "session":
        raise ValueError("Missing session")
    if rows[0]["protocol_sha256"] != sha(PROTOCOL.read_bytes()) or rows[0]["payload_sha256"] != canonical_json_hash(cases):
        raise ValueError("Session identity mismatch")
    expected = {(c["family"], c["seed"], c["variant"]): c for c in cases}
    found = {}
    for row in rows:
        if row.get("record_type") == "generation":
            key = tuple(row["key"])
            if key not in expected or key in found or row["case_sha256"] != canonical_json_hash(expected[key]):
                raise ValueError("Unexpected or changed case")
            found[key] = row
    cells = []
    seconds = {"original": 0, "review": 0}
    for key, case in expected.items():
        row = found.get(key)
        item = {"key": list(key), "original": None, "review": None}
        if row:
            original, review = row["original"], row["review"]
            old = constraint.lexical_screen(case, original)
            new = constraint.lexical_screen(case, {
                "final_text": review["text"], "status": "completed" if review["status"] in ("completed", "submitted")
                else review["status"], "tools": original["tools"]})
            for label, screen, text, status in (
                ("original", old, original["final_text"], original["status"]),
                ("review", new, review["text"], review["status"])):
                goal, _ = resolve(case)
                numbers = [Decimal(v) for v in constraint.NUMBER.findall(text)]
                required = [Decimal(str(v)) for v in (goal.height or goal.avoid_xy)]
                axes = bool(re.search(r"\bx(?:[_ -]?(?:min|max|minimum|maximum))\b", text, re.I) and
                            re.search(r"\by(?:[_ -]?(?:min|max|minimum|maximum))\b", text, re.I))
                item[label] = dict(screen, numeric_order_matches=numbers == required,
                                   explicit_xy_axis_labels=axes, status=status)
            seconds["original"] += original["model_seconds"]
            seconds["review"] += review["model_seconds"]
        cells.append(item)
    summary = {}
    metrics = ("target_mention", "destination_mention", "all_numbers_present", "meter_unit_present",
               "joint_lexical", "numeric_order_matches", "explicit_xy_axis_labels")
    for family in ("C7", "C8"):
        group = [c for c in cells if c["key"][0] == family]
        pairs = [c for c in group if c["original"] is not None]
        summary[family] = {"planned": len(group), "observed": len(pairs)}
        for metric in metrics:
            values = [(c["original"][metric], c["review"][metric]) for c in pairs]
            summary[family][metric] = {"original": sum(a for a, _ in values), "review": sum(b for _, b in values),
                "wins": sum(not a and b for a, b in values), "losses": sum(a and not b for a, b in values),
                "paired": len(values)}
    result = {"scope": "Development-only symbolic stress; review screen inherits original tool trace",
              "protocol_sha256": sha(PROTOCOL.read_bytes()), "run_sha256": sha(Path(path).read_bytes()),
              "session_end": rows[-1].get("record_type") == "session_end", "summary": summary,
              "cases": cells, "model_seconds": seconds,
              "limitations": ["No physical scenes or S1 rollouts", "Axis labels and numeric order are lexical checks",
                              "Novel numeric values share the original task templates"]}
    output = Path(out).resolve()
    if ROOT not in output.parents or output.exists():
        raise ValueError("A new project output is required")
    with output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True); f.write("\n")
    print(json.dumps(summary, sort_keys=True))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--analyze")
    p.add_argument("--analysis-output")
    for name in ("server", "python-path", "model", "project-root", "peer-project-root", "run-name"):
        p.add_argument("--" + name)
    for name in ("reserved-bytes", "gpu-index", "egl-index"):
        p.add_argument("--" + name, type=int)
    p.add_argument("--reserved-uuid", action="append", default=[])
    a = p.parse_args()
    _, cases = locked()
    if a.check_only and not a.execute and not a.analyze:
        import types
        print("Verified", len(cases), "symbolic stress cases"); return 0
    if a.analyze and not a.execute:
        if not a.analysis_output:
            p.error("Analysis output required")
        analyze(a.analyze, a.analysis_output, cases); return 0
    if not a.execute or a.check_only or a.analyze:
        p.error("Choose check, execute or analyze")
    # Reuse the verified SSH launcher with this protocol and bundle.
    launcher = runpy.run_path(str(REVIEW_RUNNER))["execute"]
    launcher.__globals__["PROTOCOL"] = PROTOCOL
    launcher.__globals__["remote_bundle"] = remote_bundle
    return launcher(a, cases)


if __name__ == "__main__":
    raise SystemExit(main())
