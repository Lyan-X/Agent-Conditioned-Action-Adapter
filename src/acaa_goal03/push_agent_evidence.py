"""Verify development-only push results and their model identities."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re

from . import fast_rua, openvla_bridge, oft_checkpoint_audit
from .context_runtime import canonical_json_hash
from .context_suite_s2_review import dependency_linked
from .drawer_agent_evidence import read
from .native_evidence import contains_private
from .push_agent import FAMILIES, TARGETS, expected_calls, make_case, normalize, validate_capture


def sha(data):
    return hashlib.sha256(data).hexdigest()


def export(raw, output, manifest, mode):
    rows = [json.loads(s) for s in raw.decode("utf-8-sig").splitlines() if s.strip()]
    keys = {"type","family","variant","mode","text","policy_text","s2_status","status","success","failure",
            "steps","first_block","first_observation_sha256","model_seconds","seconds","trace","error_type"}
    schedule = {("F",v) for v in (0,1)} if mode == "oracle" else {(f,v) for f in FAMILIES for v in (0,1)}
    if len(rows) != len(schedule) or {(r["family"],r["variant"]) for r in rows} != schedule:
        raise ValueError("Incomplete push episodes")
    for row in rows:
        if (row.get("type") != "push_agent_episode" or row.get("mode") != ("raw" if mode=="replay" else mode) or set(row)-keys or
                any(set(step)-{"action","eef_position","done"} for step in row.get("trace",[])) or contains_private(row)):
            raise ValueError("Unexpected push episode")
    data = "".join(json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n" for r in rows).encode()
    packed = gzip.compress(data,mtime=0)
    meta = {"scope":"push_agent_s1_"+mode,"source_sha256":sha(raw),"public_jsonl_sha256":sha(data),
            "gzip_sha256":sha(packed),"rows":len(rows)}
    with Path(output).open("xb") as f: f.write(packed)
    with Path(manifest).open("x",encoding="utf8") as f: json.dump(meta,f,indent=2,sort_keys=True); f.write("\n")
    return meta


def semantic(text, variant):
    if not text: return "no_text"
    s=text.lower()
    if re.search(r"\b(not|never|don't|instead|except)\b",s): return "review"
    plate=bool(re.search(r"\bplate\b",s))
    bowl=bool(re.search(r"\bbowl\b",s))
    if plate == bowl: return "review"
    if (plate and variant != 0) or (bowl and variant != 1): return "wrong_target"
    return "complete" if all(re.search(r"\b"+w+r"\b",s) for w in ("push","front","stove")) else "partial"


def analyze(directory):
    d=Path(directory)
    capture=validate_capture(json.loads((d/"PUSH_AGENT_001_CAPTURE.json").read_text(encoding="utf8")))
    prov=json.loads((d/"PUSH_AGENT_001_PROVENANCE.json").read_text(encoding="utf8"))
    for mode in ("oracle","replay","normalized"):
        session=prov["s1_sessions"][mode]
        if (session.get("model_revision")!=oft_checkpoint_audit.REVISION or
            session.get("source")!=openvla_bridge.OFT_COMMIT or
            session.get("transformers_source")!=openvla_bridge.TRANSFORMERS_COMMIT or
            session.get("libero_source")!=openvla_bridge.LIBERO_COMMIT or session.get("suite")!="libero_goal"):
            raise ValueError("Unexpected push S1 identity")
    s2,m2=read(d,"push_agent_001_S2")
    if (len(s2)!=7 or s2[0].get("tool_scaffold")!="prompt_guided_push" or
        s2[0].get("model_revision")!=fast_rua.MODEL_REVISION or
        s2[0].get("model_sha256")!=fast_rua.MODEL_SHA256 or
        s2[0].get("manifest_sha256")!=canonical_json_hash(capture)):
        raise ValueError("Unexpected push S2 identity")
    generations={(r["family"],r["variant"]):r for r in s2[1:]}
    keys={(f,v) for f in FAMILIES for v in (0,1)}
    if generations.keys()!=keys: raise ValueError("Incomplete push generations")
    counts,records,observations={},[],set()
    for mode,stem in (("oracle","push_agent_001_F"),("replay","push_agent_001_Gplus"),
                      ("normalized","push_agent_001_GplusN")):
        episodes,meta=read(d,stem)
        expected_keys={("F",v) for v in (0,1)} if mode=="oracle" else keys
        if len(episodes)!=len(expected_keys) or {(r["family"],r["variant"]) for r in episodes}!=expected_keys:
            raise ValueError("Incomplete push schedule")
        c=Counter()
        for e in episodes:
            family,variant=e["family"],e["variant"]
            if e.get("mode")!=("raw" if mode=="replay" else mode): raise ValueError("Unexpected push mode")
            if mode=="oracle":
                from .push_agent import instruction
                text=instruction(variant)
            else:
                g=generations[family,variant]
                if g.get("image_sha256")!=capture["image_sha256"] or g.get("arm")!="G+":
                    raise ValueError("Push generation mismatch")
                text=g.get("final_text") if g.get("status")=="completed" else ""
                c["language_"+semantic(text,variant)]+=1
                low=text.lower()
                conflict=bool(re.search(r"\b(not|never|don't|instead|except)\b",low))
                target=("plate" if variant==0 else "bowl")
                other=("bowl" if variant==0 else "plate")
                c["literal_target_correct"]+=bool(not conflict and re.search(r"\b"+target+r"\b",low)
                                                   and not re.search(r"\b"+other+r"\b",low))
                c["literal_destination_present"]+=bool(not conflict and "front" in low and "stove" in low)
                c["literal_push_present"]+=bool(not conflict and re.search(r"\bpush\b",low))
                c["linked_tool_trace"]+=dependency_linked(g,expected_calls(make_case(family,variant)))
            policy=normalize(text) if mode=="normalized" else text
            if e.get("text")!=text or e.get("policy_text")!=policy: raise ValueError("Push text mismatch")
            if e.get("first_observation_sha256"): observations.add(e["first_observation_sha256"])
            success=e.get("status")=="completed" and e.get("success") is True
            c["attempts"]+=1
            c["success"]+=success
            c["failure_"+str(e.get("failure") or ("none" if success else e.get("status")))]+=1
            records.append({"mode":mode,"family":family,"variant":variant,"text":text,
                            "policy_text":policy,"success":success,"failure":e.get("failure")})
        counts[mode]=dict(c)
    if len(observations)>1: raise ValueError("Push observations differ")
    return {"scope":"One exposed Goal push layout and two target objects","counts":counts,"records":records,
            "first_observations":len(observations),"s2_source_sha256":m2["source_sha256"],
            "limits":["One layout and two goals, reused for diagnosis.",
                      "The alternate object goal is a diagnostic predicate.",
                      "Tool use is prompted and language scoring is post-hoc."]}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("directory")
    p.add_argument("output")
    a=p.parse_args()
    result=analyze(a.directory)
    with Path(a.output).open("x",encoding="utf8") as f: json.dump(result,f,indent=2,sort_keys=True); f.write("\n")
    print(json.dumps(result["counts"],sort_keys=True))


if __name__=="__main__": main()
