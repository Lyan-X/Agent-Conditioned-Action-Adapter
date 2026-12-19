"""Verify procedural evidence and exact executed protocol bytes from Git."""
import argparse
import hashlib
import json
from pathlib import PurePosixPath
import subprocess

BASE="research/goal03_language/"
FIG=BASE+"figures/"


def sha(data):return hashlib.sha256(data).hexdigest()


def verify(revision):
    commit=subprocess.check_output(["git","rev-parse","--verify",revision+"^{commit}"],text=True).strip()
    cache={}
    def blob(path):
        if path not in cache:
            cache[path]=subprocess.check_output(["git","cat-file","blob",commit+":"+path],stderr=subprocess.PIPE)
        return cache[path]
    def data(path):return json.loads(blob(path))
    def check(path,expected,normalize=False):
        raw=blob(path)
        if normalize:raw=raw.decode("utf-8-sig").replace("\r\n","\n").replace("\r","\n").encode()
        if sha(raw)!=expected:raise ValueError("Hash mismatch: "+path)
    def item(directory,record):
        name=record["file"]
        if PurePosixPath(name).name!=name:raise ValueError("Invalid evidence filename")
        check(directory+name,record["sha256"])
    snapshots={
        "PROCEDURAL_LANGUAGE_DIAG_PROTOCOL.json":"PROCEDURAL_LANGUAGE_DIAG_EXECUTED_PROTOCOL.json",
        "PROCEDURAL_GEOMETRY_DIAG_PROTOCOL.json":"PROCEDURAL_GEOMETRY_DIAG_EXECUTED_PROTOCOL.json"}
    for original,executed in snapshots.items():
        if data(BASE+original)!=data(BASE+executed):raise ValueError("Protocol content changed")
    protocols=("PROCEDURAL_CONTEXT_S2_PROTOCOL.json","PROCEDURAL_RELATION_DIAG_PROTOCOL.json",
               "PROCEDURAL_LANGUAGE_DIAG_EXECUTED_PROTOCOL.json","PROCEDURAL_GEOMETRY_DIAG_EXECUTED_PROTOCOL.json",
               "PROCEDURAL_REGION_INTERVENTION_PROTOCOL.json")
    for name in protocols:
        for path,digest in data(BASE+name)["source_sha256_lf"].items():check(path,digest,True)
    capture=FIG+"procedural_context_008/"
    manifest=data(capture+"manifest.json")
    check(BASE+"PROCEDURAL_CONTEXT_S2_PROTOCOL.json",manifest["protocol_sha256"])
    for row in manifest["records"]:
        item(capture,row["state"])
        for variant in row["variants"]:
            for name in ("full","wrist"):
                if name in variant:item(capture,variant[name])
    diag=FIG+"procedural_relation_diag_009/"
    d=data(diag+"diagnosis.json")
    check(BASE+"PROCEDURAL_RELATION_DIAG_PROTOCOL.json",d["protocol_sha256"])
    check(capture+"manifest.json",d["capture_manifest_sha256"])
    for row in d["records"]:
        if "diagnostic_image" in row:item(diag,row["diagnostic_image"])
    geom=data(FIG+"procedural_geometry_diag_014.json")
    check(BASE+"PROCEDURAL_GEOMETRY_DIAG_EXECUTED_PROTOCOL.json",geom["protocol_sha256"])
    check(capture+"manifest.json",geom["capture_sha256"])
    check(diag+"diagnosis.json",geom["diagnosis_sha256"])
    intervention=data(FIG+"procedural_region_intervention_015.json")
    check(BASE+"PROCEDURAL_REGION_INTERVENTION_PROTOCOL.json",intervention["protocol_sha256"])
    check(FIG+"procedural_geometry_diag_014.json",intervention["geometry_sha256"])
    check(capture+"manifest.json",intervention["capture_sha256"])
    result=data(BASE+"PROCEDURAL_LANGUAGE_DIAG_RESULTS_002.json")
    check(BASE+"PROCEDURAL_LANGUAGE_DIAG_EXECUTED_PROTOCOL.json",result["protocol_sha256"])
    names=subprocess.check_output(["git","ls-tree","-r","--name-only",commit,"--",BASE+"runs/"],text=True).splitlines()
    runs=[n for n in names if n.endswith("_procedural_language_012.jsonl")]
    if len(runs)!=1:raise ValueError("Ambiguous language run")
    check(runs[0],result["run_sha256"])
    session=json.loads(blob(runs[0]).splitlines()[0])
    check(BASE+"PROCEDURAL_LANGUAGE_DIAG_EXECUTED_PROTOCOL.json",session["protocol_sha256"])
    check(capture+"manifest.json",session["input_manifest"]["capture_sha256"])
    check(diag+"diagnosis.json",session["input_manifest"]["diagnosis_sha256"])
    canonical=json.dumps(session["input_manifest"],sort_keys=True,separators=(",",":")).encode()
    if sha(canonical)!=session["input_manifest_sha256"]:raise ValueError("Input manifest hash mismatch")
    semantic=data(BASE+"PROCEDURAL_LANGUAGE_SEMANTIC_RESULTS.json")
    check(runs[0],semantic["run_sha256"])
    check(BASE+"PROCEDURAL_LANGUAGE_REVIEW.json",semantic["review_sha256"])
    return len(cache)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--revision",default="HEAD")
    a=p.parse_args()
    print("Verified",verify(a.revision),"procedural evidence Git objects")


if __name__=="__main__":main()
