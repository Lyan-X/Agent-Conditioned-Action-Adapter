"""Run or analyze the preregistered one-pass constraint review."""
import argparse
import base64
import collections
import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import runpy
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from acaa_goal03 import context_constraint_s2 as constraint, fast_rua
from acaa_goal03.context_runtime import canonical_json_hash
from acaa_goal03.context_suite import make_pair

PROTOCOL = ROOT / "research/goal03_language/CONSTRAINT_REVIEW_PROTOCOL_001.json"
PRIOR_RUN = "research/goal03_language/runs/g03_20261219_123056_constraint_s2_003.jsonl"
RECONSTRUCT = "scripts/audit_goal03_tool_serialization_v2.py"
BUNDLE = "scripts/run_goal03_constraint_s2_v3.py"
SYSTEM = ("You are a robot-use agent reviewing an instruction. Use the preceding tool results. "
          "Do not call additional tools. Return a complete natural-language instruction.")
REVIEW = ("Review the draft against the tool results above. Preserve the target and destination. "
          "Write every numeric carrying-height endpoint or route rectangle coordinate explicitly, "
          "with axis labels and meter units. Correct omissions in the draft. "
          "Output only the corrected instruction.")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalized(name):
    return sha((ROOT / name).read_bytes().replace(b"\r\n", b"\n"))


def payload():
    cases = runpy.run_path(str(ROOT / RECONSTRUCT))["reconstruct"]()
    prior = {}
    for line in (ROOT / PRIOR_RUN).read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        if r.get("record_type") == "generation" and r["arm"] == "G++":
            key = (r["family"], r["seed"], r["variant"])
            if key in prior:
                raise ValueError("Duplicate prior generation")
            prior[key] = r
    result = []
    for case in cases:
        family, seed, variant, arm = case["key"]
        if arm != "G++":
            continue
        key = (family, seed, variant)
        row = prior[key]
        step = case["steps"][-1]
        if step["tool_payloads"] == []:
            raise ValueError("Review requires recorded tool results")
        messages = copy.deepcopy(step["messages"])
        messages[0] = fast_rua.text_message("system", SYSTEM)
        messages.append(fast_rua.text_message("assistant", row["final_text"]))
        messages.append(fast_rua.text_message("user", REVIEW))
        result.append({"key": list(key), "messages": messages, "schemas": step["schemas"]})
    if len(result) != 16 or len(prior) != 16:
        raise ValueError("Unexpected review population")
    return result, prior


def locked():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8-sig"))
    for name, expected in protocol["source_sha256_lf"].items():
        if normalized(name) != expected:
            raise ValueError("Changed source: " + name)
    if normalized(PRIOR_RUN) != protocol["prior_run_sha256_lf"]:
        raise ValueError("Changed prior run")
    cases, prior = payload()
    if canonical_json_hash(cases) != protocol["payload_sha256"]:
        raise ValueError("Changed review payload")
    return protocol, cases, prior


def remote_bundle(cases):
    previous = runpy.run_path(str(ROOT / BUNDLE))["bundle"]()[0]
    source = base64.b64decode(previous)
    ending = b"module.main()\n"
    if not source.endswith(ending):
        raise ValueError("Unexpected prior bundle")
    module = base64.b64encode((ROOT / "src/acaa_goal03/constraint_review.py").read_bytes()).decode()
    data = base64.b64encode(json.dumps(cases, ensure_ascii=True).encode()).decode()
    suffix = """
review = types.ModuleType('acaa_goal03.constraint_review')
review.__package__ = 'acaa_goal03'
sys.modules['acaa_goal03.constraint_review'] = review
exec(compile(base64.b64decode(%r), '<goal03-review>', 'exec'), review.__dict__)
review.CASES = __import__('json').loads(base64.b64decode(%r))
sys.modules['acaa_goal03.constraint_runtime_memory'].install()
review.main()
""" % (module, data)
    return base64.b64encode(source[:-len(ending)] + suffix.encode())


def execute(a, cases):
    required = ("server", "python_path", "model", "project_root", "peer_project_root",
                "reserved_bytes", "gpu_index", "egl_index", "run_name")
    if any(getattr(a, n) is None for n in required):
        raise ValueError("Explicit resource arguments are required")
    if not re.fullmatch(r"[A-Za-z0-9_.@][A-Za-z0-9_.@-]*", a.server):
        raise ValueError("Invalid server")
    if not re.fullmatch(r"g03_[a-z0-9_]+", a.run_name):
        raise ValueError("Invalid run name")
    if any(not PurePosixPath(x).is_absolute() or ".." in PurePosixPath(x).parts for x in
           (a.python_path, a.model, a.project_root, a.peer_project_root)):
        raise ValueError("Absolute remote paths required")
    if min(a.reserved_bytes, a.gpu_index, a.egl_index) < 0:
        raise ValueError("Negative resource argument")
    cmd = ["env", "PYTHONDONTWRITEBYTECODE=1", "CUDA_CACHE_DISABLE=1", "HF_HUB_OFFLINE=1",
           "TRANSFORMERS_OFFLINE=1", a.python_path, "-B", "-c",
           "import base64,sys;exec(compile(base64.b64decode(sys.stdin.buffer.read()),'<goal03>','exec'))",
           "--model", a.model, "--project-root", a.project_root, "--peer-project-root", a.peer_project_root,
           "--reserved-bytes", str(a.reserved_bytes), "--gpu-index", str(a.gpu_index), "--egl-index",
           str(a.egl_index), "--protocol-sha256", sha(PROTOCOL.read_bytes()), "--execute"]
    for uuid in a.reserved_uuid:
        cmd.extend(["--reserved-uuid", uuid])
    out = ROOT / "research/goal03_language/runs" / (a.run_name + ".jsonl")
    log = ROOT / ".tmp" / (a.run_name + ".private.stderr.log")
    if out.exists() or log.exists():
        raise FileExistsError("Run name already used")
    data = remote_bundle(cases)
    with out.open("xb") as stdout, log.open("xb") as stderr:
        result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ForwardAgent=no", "-o",
                                 "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10",
                                 a.server, shlex.join(cmd)], input=data, stdout=stdout, stderr=stderr)
    print("Run", a.run_name, "exit", result.returncode, "bytes", out.stat().st_size)
    return result.returncode


def analyze(a, cases, prior):
    rows = [json.loads(line) for line in Path(a.analyze).read_text(encoding="utf8").splitlines() if line.strip()]
    if not rows or rows[0].get("record_type") != "session":
        raise ValueError("Missing session")
    if rows[0]["protocol_sha256"] != sha(PROTOCOL.read_bytes()) or rows[0]["payload_sha256"] != canonical_json_hash(cases):
        raise ValueError("Session identity mismatch")
    expected = {tuple(c["key"]): c for c in cases}
    found = {}
    for row in rows:
        if row.get("record_type") == "generation":
            key = tuple(row["key"])
            if key not in expected or key in found or row["prompt_sha256"] != canonical_json_hash(expected[key]["messages"]):
                raise ValueError("Unexpected, duplicate or changed generation")
            found[key] = row
    cells = []
    for key, case in expected.items():
        family, seed, variant = key
        original = prior[key]
        fixture = next(c for c in make_pair(family, seed) if c["variant"] == variant)
        old_screen = constraint.lexical_screen(fixture, original)
        row = found.get(key)
        new_screen = None
        if row:
            new_screen = constraint.lexical_screen(fixture, {
                "final_text": row["text"], "status": "completed" if row["status"] in ("completed", "submitted") else row["status"],
                "tools": original["tools"]})
        cells.append({"key": list(key), "original": old_screen, "review": new_screen,
                      "status": row["status"] if row else "missing"})
    summary = {}
    for family in ("C7", "C8"):
        group = [c for c in cells if c["key"][0] == family]
        summary[family] = {"planned": len(group), "observed": sum(c["review"] is not None for c in group)}
        for metric in ("target_mention", "destination_mention", "all_numbers_present", "meter_unit_present", "joint_lexical"):
            pairs = [(c["original"][metric], c["review"][metric]) for c in group if c["review"] is not None]
            summary[family][metric] = {"original": sum(x for x, _ in pairs), "review": sum(y for _, y in pairs),
                                     "wins": sum(not x and y for x, y in pairs),
                                     "losses": sum(x and not y for x, y in pairs), "paired": len(pairs)}
    result = {"scope": "Exploratory text-only review; joint lexical screen inherits the original tool trace.",
              "protocol_sha256": sha(PROTOCOL.read_bytes()), "run_sha256": sha(Path(a.analyze).read_bytes()),
              "session_end": bool(rows[-1].get("record_type") == "session_end"),
              "summary": summary, "cases": cells, "model_seconds": sum(r["model_seconds"] for r in found.values()),
              "limitations": ["Shared symbolic templates and previously observed drafts",
                              "Numeric screen does not verify axis assignment or semantic correctness",
                              "No S1 rollout or hidden-state comparison"]}
    if not a.analysis_output:
        raise ValueError("A new analysis output path is required")
    out = Path(a.analysis_output).resolve()
    if ROOT not in out.parents or out.exists():
        raise ValueError("New project output required")
    with out.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True); f.write("\n")
    print(json.dumps(summary, sort_keys=True))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--analyze")
    p.add_argument("--analysis-output")
    for n in ("server", "python-path", "model", "project-root", "peer-project-root", "run-name"):
        p.add_argument("--" + n)
    for n in ("reserved-bytes", "gpu-index", "egl-index"):
        p.add_argument("--" + n, type=int)
    p.add_argument("--reserved-uuid", action="append", default=[])
    a = p.parse_args()
    _, cases, prior = locked()
    if a.check_only and not a.execute and not a.analyze:
        print("Verified", len(cases), "fixed review cases"); return 0
    if a.analyze and not a.execute:
        analyze(a, cases, prior); return 0
    if not a.execute or a.check_only or a.analyze:
        p.error("Choose check, execute or analyze")
    return execute(a, cases)


if __name__ == "__main__":
    raise SystemExit(main())
