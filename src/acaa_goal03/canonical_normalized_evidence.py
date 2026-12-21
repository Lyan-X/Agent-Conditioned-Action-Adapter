"""Verify the post-hoc syntax control for the canonical language baseline."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from . import canonical_evidence, context_analysis as ca, oft_checkpoint_audit, openvla_bridge
from .context_runtime import canonical_json_hash
from .drawer_agent_evidence import read
from .standard_language_normalization import normalize


def analyze(directory):
    d=Path(directory)
    baseline=canonical_evidence.analyze(d)
    s2,m2=canonical_evidence.read(d,"s2")
    old,mold=canonical_evidence.read(d,"s1")
    new,mnew=read(d,"canonical_001_S1N")
    manifest=json.loads((d/"DEVELOPMENT_001_MANIFEST.json").read_text(encoding="utf8"))
    if (new[0].get("model_revision")!=oft_checkpoint_audit.REVISION or
        new[0].get("source")!=openvla_bridge.OFT_COMMIT or
        new[0].get("transformers_source")!=openvla_bridge.TRANSFORMERS_COMMIT or
        new[0].get("libero_source")!=openvla_bridge.LIBERO_COMMIT or new[0].get("arm")!="G+"):
        raise ValueError("Unexpected normalized S1 identity")
    key=lambda r:(r["layout"],r["family"],r["variant"])
    generated={key(r):r for r in s2[1:]}
    before={key(r):r for r in old[1:]}
    after={key(r):r for r in new[1:]}
    layouts={"libero_spatial_t%d_s%d"%(r["task_id"],r["state_id"]):r for r in manifest["layouts"]}
    if len(new)!=25 or generated.keys()!=before.keys() or before.keys()!=after.keys():
        raise ValueError("Incomplete normalized schedule")
    counts,groups,records=Counter(),defaultdict(Counter),[]
    left,right={},{}
    for k in sorted(after):
        layout,family,variant=k
        gen,old_ep,new_ep=generated[k],before[k],after[k]
        raw=gen["final_text"] if gen["status"]=="completed" else ""
        expected=normalize(raw)
        if (old_ep.get("text")!=raw or new_ep.get("text")!=expected or
            gen.get("image_sha256")!=layouts[layout]["s2_image_sha256"] or
            new_ep.get("first_observation_sha256") not in (None,layouts[layout]["initial_observation_sha256"]) or
            any(new_ep.get(f)!=old_ep.get(f) for f in ("initial_state_sha256","initial_observation_sha256",
                                                       "initial_relations_sha256","initial_relation_audit"))):
            raise ValueError("Normalized input provenance mismatch")
        left[k]=old_ep.get("status")=="completed" and old_ep.get("success") is True
        right[k]=new_ep.get("status")=="completed" and new_ep.get("success") is True
        for counter in (counts,groups[family]):
            counter["attempts"]+=1
            counter["success"]+=right[k]
            counter["changed_text"]+=raw!=expected
            counter["failure_"+str(new_ep.get("failure") or "none")]+=1
            counter["token_mismatches"]+=sum(x.get("matches_untruncated_text") is not True
                                               for x in new_ep.get("processor_calls",[]))
        records.append({"layout":layout,"family":family,"variant":variant,"source_text":raw,
            "policy_text":expected,"raw_success":left[k],"success":right[k],"failure":new_ep.get("failure")})
    pairs=defaultdict(list)
    for (layout,family,variant),ok in right.items(): pairs[layout,family].append(ok)
    counts["paired_manipulation_pairs"]=len(pairs)
    counts["paired_manipulation_success"]=sum(all(v) for v in pairs.values())
    return {"scope":"Post-hoc syntax control for preferred-grammar language on exposed layouts",
            "source_sha256":{"s2":m2["source_sha256"],"raw_s1":mold["source_sha256"],
                             "normalized_s1":mnew["source_sha256"]},
            "counts":dict(counts),"families":{k:dict(v) for k,v in groups.items()},
            "gc_to_normalized":ca.paired_difference(left,right),"records":records,
            "limits":["The same four exposed layouts and generated texts are reused.",
                      "The prompt and normalization were selected after earlier development results.",
                      "Bootstrap intervals over four layouts are descriptive."]}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("directory")
    p.add_argument("output")
    a=p.parse_args()
    result=analyze(a.directory)
    with Path(a.output).open("x",encoding="utf8") as f: json.dump(result,f,indent=2,sort_keys=True); f.write("\n")
    print(json.dumps(result["counts"],sort_keys=True))


if __name__=="__main__": main()
