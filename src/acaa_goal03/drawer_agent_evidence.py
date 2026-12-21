"""Verify and summarize the one-layout drawer agent pilot."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import statistics

from . import fast_rua, oft_checkpoint_audit, openvla_bridge
from .context_runtime import canonical_json_hash
from .context_suite_s2_review import dependency_linked
from .drawer_agent import GOALS, LEVELS, normalize_instruction, validate_capture
from .native_evidence import contains_private
from .skill_contexts import make_skill_case, structured

FIELDS = frozenset(("type", "family", "variant", "text", "s2_status", "status", "success", "failure",
    "steps", "first_block", "first_observation_sha256", "model_seconds", "seconds", "trace", "error_type", "policy_text"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sanitize(row):
    if row.get("type") != "drawer_agent_episode" or set(row) - FIELDS:
        raise ValueError("Unexpected drawer episode fields")
    if any(set(s) - {"action", "eef_position", "done"} for s in row.get("trace", [])) or contains_private(row):
        raise ValueError("Unexpected drawer trace")
    json.dumps(row, allow_nan=False)
    return row


def export(raw, output, manifest):
    rows = [sanitize(json.loads(s)) for s in raw.decode("utf-8-sig").splitlines() if s.strip()]
    if len(rows) != 6 or {(r["family"], r["variant"]) for r in rows} != {
        (f,v) for f in ("C1","C3","C5") for v in (0,1)}:
        raise ValueError("Incomplete drawer episodes")
    data = "".join(json.dumps(r, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n" for r in rows).encode()
    packed = gzip.compress(data, mtime=0)
    meta = {"scope": "drawer_agent_s1", "source_sha256": sha(raw), "public_jsonl_sha256": sha(data),
            "gzip_sha256": sha(packed), "rows": len(rows)}
    with Path(output).open("xb") as f: f.write(packed)
    with Path(manifest).open("x", encoding="utf8") as f: json.dump(meta, f, indent=2, sort_keys=True); f.write("\n")
    return meta


def read(directory, stem):
    base = Path(directory) / "runs" / stem
    packed = base.with_suffix(".jsonl.gz").read_bytes()
    meta = json.loads(base.with_suffix(".manifest.json").read_text(encoding="utf8"))
    raw = gzip.decompress(packed)
    rows = [json.loads(s) for s in raw.decode().splitlines() if s.strip()]
    if sha(packed) != meta["gzip_sha256"] or sha(raw) != meta["public_jsonl_sha256"] or len(rows) != meta["rows"]:
        raise ValueError("Drawer evidence checksum mismatch")
    if contains_private(rows): raise ValueError("Private content in drawer evidence")
    return rows, meta


def semantic(text, variant):
    if not isinstance(text, str) or not text.strip(): return "no_text"
    s = text.lower()
    if re.search(r"\b(not|never|don't|instead|except)\b", s): return "review"
    level, other = LEVELS[variant], LEVELS[1-variant]
    if re.search(r"\b"+other+r"\b", s): return "wrong_target"
    return "complete" if all(re.search(r"\b"+w+r"\b", s) for w in ("open",level,"drawer","cabinet")) else "partial"


def analyze(directory, normalized=False):
    directory = Path(directory)
    capture = validate_capture(json.loads((directory/"DRAWER_AGENT_001_CAPTURE.json").read_text(encoding="utf8")))
    s2, m2 = read(directory, "drawer_agent_001_S2")
    s1, m1 = read(directory, "drawer_agent_001_S1N" if normalized else "drawer_agent_001_S1")
    provenance = json.loads((directory/"DRAWER_AGENT_001_PROVENANCE.json").read_text(encoding="utf8"))
    session = provenance["s1_session"]
    if (session.get("model_revision") != oft_checkpoint_audit.REVISION or session.get("source") != openvla_bridge.OFT_COMMIT or
            session.get("transformers_source") != openvla_bridge.TRANSFORMERS_COMMIT or
            session.get("libero_source") != openvla_bridge.LIBERO_COMMIT or session.get("suite") != "libero_goal"):
        raise ValueError("Unexpected drawer S1 identity")
    if (len(s2) != 7 or len(s1) != 6 or s2[0].get("tool_scaffold") != "prompt_guided_drawer" or
            s2[0].get("model_revision") != fast_rua.MODEL_REVISION or
            s2[0].get("model_sha256") != fast_rua.MODEL_SHA256 or
            s2[0].get("manifest_sha256") != canonical_json_hash(capture)):
        raise ValueError("Unexpected drawer session")
    gen = {(r["family"],r["variant"]):r for r in s2[1:]}
    eps = {(r["family"],r["variant"]):r for r in s1}
    keys = {(f,v) for f in ("C1","C3","C5") for v in (0,1)}
    if gen.keys()!=keys or eps.keys()!=keys: raise ValueError("Incomplete drawer schedule")
    counts, records, observations = Counter(), [], set()
    for key in sorted(keys):
        family, variant = key
        g,e = gen[key],eps[key]
        text = g.get("final_text") if g.get("status") == "completed" else ""
        if (g.get("image_sha256") != capture["image_sha256"] or g.get("arm") != "G+" or
                e.get("text") != text or e.get("s2_status") != g.get("status")):
            raise ValueError("Drawer language provenance mismatch")
        if normalized and e.get("policy_text") != normalize_instruction(text):
            raise ValueError("Drawer normalized policy input mismatch")
        if not normalized and "policy_text" in e: raise ValueError("Unexpected normalized input")
        if e.get("first_observation_sha256"): observations.add(e["first_observation_sha256"])
        case = make_skill_case("drawer",family,variant)
        expected = structured(case)[2] if family != "C5" else []
        linked = dependency_linked(g, expected)
        label = semantic(text, variant)
        success = e.get("status") == "completed" and e.get("success") is True
        counts["attempts"] += 1
        counts["success"] += success
        counts["language_"+label] += 1
        counts["linked_tool_trace"] += linked
        legal = {r["name"]: r for r in expected}
        for call in g.get("tools", []):
            if call.get("kind") == "submission": continue
            counts["tool_attempted"] += 1
            ref = legal.get(call.get("name"))
            valid = bool(ref and not call.get("error") and all(call.get(k) == ref[k] for k in ("name","arguments","result")))
            counts["tool_valid_required_calls"] += valid
            counts["tool_invalid_calls"] += not valid
        counts["failure_"+str(e.get("failure") or ("none" if success else e.get("status")))] += 1
        records.append({"family":family,"variant":variant,"text":text,"language":label,
                        "linked_tool_trace":linked,"success":success,"failure":e.get("failure"),
                        "policy_text":e.get("policy_text",text)})
    if len(observations)>1: raise ValueError("Drawer first observations differ")
    return {"scope":("One exposed drawer scene, post-hoc normalized S2 language" if normalized else
                      "One exposed official drawer scene, six guided S2 generations and replays"),
            "source_sha256":{"s2":m2["source_sha256"],"s1":m1["source_sha256"]},
            "counts":dict(counts),"records":records,"first_observations":len(observations),
            "limits":["One layout and two goals, reused for diagnosis.",
                      "Language scoring is a post-hoc literal screen.",
                      "Tool choice is prompted and the submission tool is provided."]}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("directory")
    p.add_argument("output")
    p.add_argument("--normalized", action="store_true")
    a=p.parse_args()
    result=analyze(a.directory, a.normalized)
    with Path(a.output).open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,sort_keys=True); f.write("\n")
    print(json.dumps(result["counts"],sort_keys=True))


if __name__=="__main__": main()
