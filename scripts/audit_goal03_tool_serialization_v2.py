"""Audit the serialized inputs of recorded Fast-RUA constraint generations on CPU.

Only processor files are read. No model weights, GPU, network or remote writes
are used by the worker. The original generation logs remain unchanged.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from acaa_goal03 import context_constraint_s2 as constraint
from acaa_goal03 import context_suite_s2 as suite
from acaa_goal03 import fast_rua
from acaa_goal03.context_runtime import canonical_json_hash
from acaa_goal03.context_suite import make_pair, resolve

PROTOCOL = ROOT / "research/goal03_language/TOOL_SERIALIZATION_PROTOCOL_002.json"
SOURCE_FILES = (
    "scripts/audit_goal03_tool_serialization_v2.py",
    "src/acaa_goal03/context_constraint_s2.py",
    "src/acaa_goal03/context_suite_s2.py",
    "src/acaa_goal03/context_suite.py",
    "src/acaa_goal03/fast_rua.py",
    "src/acaa_goal03/context_runtime.py",
)
RUN = "research/goal03_language/runs/g03_20261219_123056_constraint_s2_003.jsonl"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def normalized_sha(name):
    return digest((ROOT / name).read_bytes().replace(b"\r\n", b"\n"))


def reconstruct():
    rows = [json.loads(line) for line in (ROOT / RUN).read_text(encoding="utf8").splitlines()]
    cases = []
    seen = set()
    for row in rows:
        if row.get("record_type") != "generation":
            continue
        key = (row["family"], row["seed"], row["variant"], row["arm"])
        if key in seen:
            raise ValueError("Duplicate generation")
        seen.add(key)
        case = next(c for c in make_pair(row["family"], row["seed"]) if c["variant"] == row["variant"])
        if canonical_json_hash(case) != row["case_sha256"]:
            raise ValueError("Changed case")
        messages = constraint.messages_for(case, row["arm"])
        if canonical_json_hash(messages) != row["prompt_sha256"]:
            raise ValueError("Changed initial prompt")
        schemas = [suite.schema(n) for n in suite.TOOL_KEYS if case["tables"][n]] + [suite.SUBMIT]
        trace_index, payloads = 0, []
        steps = []
        for step, generation in enumerate(row["generated"]):
            steps.append({"messages": copy.deepcopy(messages), "schemas": schemas,
                          "expected_tokens": generation["input_tokens"], "tool_payloads": payloads[:]})
            calls = fast_rua.parse_reply(generation["text"])
            if not calls or (len(calls) == 1 and calls[0][0] == "submit_instruction"):
                if step != len(row["generated"]) - 1:
                    raise ValueError("Unexpected generation after final response")
                break
            messages.append({"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls]})
            for name, arguments in calls:
                try:
                    result, error = suite.dispatch(case, name, arguments), None
                except ValueError as exc:
                    result, error = {"error": str(exc)}, str(exc)
                expected = row["tools"][trace_index]
                if any(expected.get(k) != v for k, v in
                       (("name", name), ("arguments", arguments), ("result", result), ("error", error))):
                    raise ValueError("Reconstructed tool trace differs")
                trace_index += 1
                text = json.dumps(result, sort_keys=True)
                payloads.append(text)
                messages.append(fast_rua.text_message("tool", text))
        goal, _ = resolve(case)
        cases.append({"key": list(key), "bounds": [str(x) for x in (goal.height or goal.avoid_xy)],
                      "steps": steps})
    if len(cases) != 32:
        raise ValueError("Unexpected recorded generation count")
    return cases


WORKER = r"""
import contextlib, hashlib, json, os, sys
def readonly(event, args):
    if event == "open":
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        if (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)):
            raise PermissionError("write blocked")
    if event in {"os.mkdir", "os.remove", "os.rmdir", "os.rename", "os.link", "os.symlink",
                 "os.chmod", "os.chown", "os.utime", "os.truncate", "socket.connect"}:
        raise PermissionError("mutation or network blocked")
sys.dont_write_bytecode = True
sys.addaudithook(readonly)
try:
    data = json.load(sys.stdin)
    with contextlib.redirect_stdout(sys.stderr):
        from transformers import AutoProcessor
        import transformers
        processor = AutoProcessor.from_pretrained(os.environ["GOAL03_MODEL"], local_files_only=True)
        rows = []
        for case in data:
            steps = []
            for step in case["steps"]:
                options = dict(tools=step["schemas"], add_generation_prompt=True, enable_thinking=False)
                rendered = processor.apply_chat_template(step["messages"], tokenize=False, **options)
                tokens = processor.apply_chat_template(step["messages"], tokenize=True, return_dict=True,
                                                        return_tensors="pt", **options)
                count = int(tokens["input_ids"].shape[-1])
                steps.append({"tokens": count, "expected_tokens": step["expected_tokens"],
                              "tool_payloads": len(step["tool_payloads"]),
                              "payloads_present": sum(p in rendered for p in step["tool_payloads"]),
                              "bounds_present": all(b in rendered for b in case["bounds"]),
                              "rendered_sha256": hashlib.sha256(rendered.encode()).hexdigest()})
            rows.append({"key": case["key"], "steps": steps})
    print(json.dumps({"status": "ok", "transformers": transformers.__version__, "cases": rows}))
except BaseException as exc:
    print(json.dumps({"status": "error", "error_type": type(exc).__name__}))
"""

BOOTSTRAP = r"""
import json, os, re, subprocess, sys
from pathlib import Path
request = request_data
handoff = Path(request["handoff"])
if not handoff.is_file():
    print(json.dumps({"status": "error", "error_type": "MissingHandoff"})); raise SystemExit()
text = handoff.read_text(encoding="utf8")
prefix = str(handoff.parents[2]) + "/"
names = set(x.rstrip(".,;:]}") for x in re.findall(re.escape(prefix) + r"[^\s`\"'<>|，；、。()（）]+", text))
models = set()
for s in names:
    if "fast" in s.lower() and "rua" in s.lower():
        p = Path(s); p = p.parent if p.is_file() else p
        if p.is_dir() and (p / "tokenizer_config.json").is_file() and (p / "model.safetensors").is_file():
            models.add(p)
if len(models) != 1:
    print(json.dumps({"status": "error", "error_type": "AmbiguousModel"})); raise SystemExit()
bins = {sys.executable}
for s in names:
    if re.search(r"/bin/python(?:3(?:\.\d+)?)?$", s) and os.path.isfile(s) and os.access(s, os.X_OK):
        bins.add(s)
env = {**os.environ, "GOAL03_MODEL": str(next(iter(models))), "CUDA_VISIBLE_DEVICES": "",
       "PYTHONDONTWRITEBYTECODE": "1", "CUDA_CACHE_DISABLE": "1", "HF_HUB_OFFLINE": "1",
       "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
       "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "WANDB_DISABLED": "true"}
results = []
for b in sorted(bins):
    probe = subprocess.run([b, "-B", "-c", "import importlib.util;print(int(importlib.util.find_spec('transformers') is not None))"],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=20)
    if probe.returncode or probe.stdout.strip() != b"1":
        continue
    try:
        child = subprocess.run([b, "-B", "-c", request["worker"]], input=json.dumps(request["cases"]).encode(),
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=180)
        result = json.loads(child.stdout) if child.returncode == 0 else {"status": "error", "error_type": "WorkerExit"}
    except (ValueError, subprocess.TimeoutExpired):
        result = {"status": "error", "error_type": "WorkerTimeoutOrOutput"}
    results.append(result)
print(json.dumps({"status": "ok", "workers": results}))
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--server")
    p.add_argument("--handoff")
    p.add_argument("--output")
    args = p.parse_args()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8-sig"))
    for name, expected in protocol["source_sha256_lf"].items():
        if normalized_sha(name) != expected:
            raise ValueError("Source changed after audit lock")
    if normalized_sha(RUN) != protocol["run_sha256_lf"]:
        raise ValueError("Recorded generation log changed")
    cases = reconstruct()
    if args.check_only and not args.execute:
        print("Verified", len(cases), "recorded generations")
        return
    if not args.execute or not args.server or not args.handoff or not args.output:
        p.error("Execution needs server, private handoff and a new output path")
    if not re.fullmatch(r"[A-Za-z0-9_.@][A-Za-z0-9_.@-]*", args.server):
        p.error("Invalid server")
    output = Path(args.output).resolve()
    if output.exists() or ROOT not in output.parents:
        p.error("Output must be a new file inside the project")
    if sys.platform == "win32" and output.drive.upper() != "D:":
        p.error("Windows output must be on D:")
    request = {"bootstrap": BOOTSTRAP, "worker": WORKER, "cases": cases, "handoff": args.handoff}
    command = "python3 -B -c " + shlex.quote(
        "import json,sys;request_data=json.load(sys.stdin);exec(request_data['bootstrap'])")
    result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ForwardAgent=no",
                             "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10",
                             args.server, command], input=json.dumps(request).encode(),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=420)
    if result.returncode:
        raise RuntimeError("Read-only remote audit failed")
    report = json.loads(result.stdout)
    report.update(scope="CPU processor replay of recorded symbolic generations; no model inference",
                  protocol_sha256=digest(PROTOCOL.read_bytes()), generations=len(cases))
    with output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, indent=2, sort_keys=True); f.write("\n")
    print("Recorded", len(cases), "generations; processor workers:", len(report.get("workers", [])))


if __name__ == "__main__":
    main()
