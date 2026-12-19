"""Replay frozen drawer layouts while preserving static fixture placement."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

from acaa_goal03.drawer_layouts import ROOT, OFFSETS, load_protocol, translated_cabinet, sha

REPLAY_PROTOCOL=ROOT/"research/goal03_language/DRAWER_LAYOUT_REPLAY_PROTOCOL.json"
EVIDENCE=ROOT/"research/goal03_language/runs/g03_20261219_drawer_layouts_001"
AUDIT=ROOT/"research/goal03_language/DRAWER_REPLAY_AUDIT.json"


def verify():
    load_protocol()
    p=json.loads(REPLAY_PROTOCOL.read_text(encoding="utf-8"))
    for name,expected in p["source_sha256_lf"].items():
        path=(ROOT/name).resolve()
        if ROOT not in path.parents or sha(path.read_text(encoding="utf-8-sig").encode())!=expected:
            raise ValueError("Locked source changed: "+name)
    for path,key in ((AUDIT,"audit_sha256"),(EVIDENCE/"records.jsonl","original_raw_sha256")):
        if sha(path.read_bytes())!=p[key]: raise ValueError("Evidence hash mismatch")
    audit=json.loads(AUDIT.read_text(encoding="utf-8"))["records"]
    direct=[r for r in audit if not r["extra_reset"]]
    if len(direct)!=16 or not all(r.get("state_matches") and r.get("handle_matches") for r in direct):
        raise ValueError("Direct restoration was not verified for all layouts")
    return p


class CheckedEnv:
    def __init__(self,env,expected):
        self.env=env.env
        self.wrapped=env
        self.expected=expected
        self.steps=0
    def __getattr__(self,name):
        return getattr(self.wrapped,name)
    def step(self,action):
        result=self.wrapped.step(action)
        self.steps+=1
        if self.steps==10:
            core=self.env
            gid=core.sim.model.geom_name2id("wooden_cabinet_1_g29")
            if math.dist(core.sim.data.geom_xpos[gid].tolist(),self.expected)>1e-8:
                raise ValueError("Stabilized fixture mismatch")
        return result


def run(a):
    p=verify()
    if not a.execute: raise ValueError("Execution requires --execute")
    config,out=Path(a.config_dir).resolve(),Path(a.output).resolve()
    if os.name=="nt" and any(x.drive.upper()!="D:" for x in (config,out)):
        raise ValueError("Windows outputs must remain on D:")
    if config.exists() or out.exists(): raise FileExistsError("Fresh paths required")
    from acaa_goal03.physics_skill_probe import setup,create_env
    from acaa_goal03.physics_cross_skill_v4 import derived_pairs,controlled
    ControlEnv,np=setup(a.libero_source,config)
    registry=json.loads((ROOT/"research/goal03_language/candidate_registry.json").read_text(encoding="utf-8-sig"))
    pairs=derived_pairs(a.libero_source,config,registry,a.candidate_dir)
    base=[path.read_text(encoding="utf-8") for path in pairs["drawer"][0]]
    goals=pairs["drawer"][1]
    rows=[json.loads(s) for s in (EVIDENCE/"records.jsonl").read_text(encoding="utf-8").splitlines()]
    geometry={r["layout"]:r for r in rows if r["type"]=="geometry"}
    if not next(r["passed"] for r in rows if r["type"]=="geometry_gate"):
        raise ValueError("Original geometry gate failed")
    paths={}
    for i,(dx,dy) in enumerate(OFFSETS):
        paths[i]=[]
        for v in (0,1):
            text=translated_cabinet(base[v],dx,dy)
            if sha(text.encode())!=geometry[i]["bddl_sha256_lf"][v]:
                raise ValueError("Definition differs from original")
            path=config/("replay_"+str(i)+"_v"+str(v)+".bddl")
            with path.open("x",encoding="utf-8",newline="\n") as f: f.write(text)
            paths[i].append(path)
    with out.open("x",encoding="utf-8",newline="\n") as stream:
        def write(row):
            stream.write(json.dumps(row,sort_keys=True)+"\n")
            stream.flush()
        write({"type":"session","protocol_sha256":sha(REPLAY_PROTOCOL.read_bytes()),
               "source_sha256":p["original_raw_sha256"],"scope":"privileged CPU replay"})
        for i in range(len(OFFSETS)):
            g=geometry[i]
            state_path=EVIDENCE/("state_"+str(i)+".npy")
            if sha(state_path.read_bytes())!=g["state_file_sha256"]:
                raise ValueError("State file differs")
            state=np.load(state_path,allow_pickle=False)
            if sha(state.tobytes())!=g["state_sha256"]: raise ValueError("State differs")
            for v in (0,1):
                start=time.perf_counter()
                row={"type":"episode","layout":i,"variant":v,"state_sha256":g["state_sha256"]}
                env=None
                checked=None
                try:
                    env=create_env(ControlEnv,np,paths[i][v],p["seed"])
                    env.set_init_state(state)
                    if sha(env.get_sim_state().tobytes())!=g["state_sha256"]:
                        raise ValueError("Restored state mismatch")
                    checked=CheckedEnv(env,g["handle"])
                    row.update(controlled(checked,"drawer",v,goals,np),status="completed")
                except Exception as e:
                    row.update(status="error",success=False,error_type=type(e).__name__,
                               steps_before_error=checked.steps if checked else 0)
                finally:
                    if env is not None: env.close()
                row["seconds"]=time.perf_counter()-start
                write(row)
        write({"type":"end","episodes":2*len(OFFSETS)})


def main():
    p=argparse.ArgumentParser()
    for name in ("libero-source","candidate-dir","config-dir","output"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--execute",action="store_true")
    run(p.parse_args())


if __name__=="__main__":
    main()
