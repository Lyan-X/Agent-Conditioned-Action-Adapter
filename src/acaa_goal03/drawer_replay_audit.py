"""Diagnose static fixture placement across reset and state restoration."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from acaa_goal03.drawer_layouts import ROOT, OFFSETS, load_protocol, translated_cabinet, sha


def run(a):
    protocol=load_protocol()
    from acaa_goal03.physics_skill_probe import setup, create_env
    from acaa_goal03.physics_cross_skill_v4 import derived_pairs
    config=Path(a.config_dir).resolve()
    if config.exists() or Path(a.output).exists():
        raise FileExistsError("Fresh paths required")
    ControlEnv,np=setup(a.libero_source,config)
    registry=json.loads((ROOT/"research/goal03_language/candidate_registry.json").read_text(encoding="utf-8-sig"))
    pairs=derived_pairs(a.libero_source,config,registry,a.candidate_dir)
    base=[p.read_text(encoding="utf-8") for p in pairs["drawer"][0]]
    evidence=Path(a.evidence)
    raw=(evidence/"records.jsonl").read_bytes()
    rows=[json.loads(line) for line in raw.decode().splitlines()]
    geometry={r["layout"]:r for r in rows if r["type"]=="geometry"}
    result=[]
    for i,(dx,dy) in enumerate(OFFSETS):
        g=geometry[i]
        if g["status"]!="valid":
            continue
        state=np.load(evidence/("state_"+str(i)+".npy"),allow_pickle=False)
        if sha(state.tobytes())!=g["state_sha256"]:
            raise ValueError("State mismatch")
        for variant in (0,1):
            path=config/("layout_"+str(i)+"_v"+str(variant)+".bddl")
            text=translated_cabinet(base[variant],dx,dy)
            if sha(text.encode())!=g["bddl_sha256_lf"][variant]:
                raise ValueError("Definition mismatch")
            path.write_text(text,encoding="utf-8")
            for reset in (True,False):
                row={"layout":i,"variant":variant,"extra_reset":reset}
                env=None
                stage="create"
                try:
                    env=create_env(ControlEnv,np,path,protocol["seed"])
                    if reset:
                        stage="reset"
                        env.seed(0)
                        env.reset()
                    stage="restore"
                    env.set_init_state(state)
                    row["state_matches"]=sha(env.get_sim_state().tobytes())==g["state_sha256"]
                    stage="stabilize"
                    for _ in range(10):
                        _,_,done,_=env.step([0,0,0,0,0,0,-1])
                        if done: raise ValueError("Stabilization terminated")
                    stage="handle"
                    core=env.env
                    gid=core.sim.model.geom_name2id("wooden_cabinet_1_g29")
                    position=core.sim.data.geom_xpos[gid].tolist()
                    row["handle_distance_m"]=math.dist(position,g["handle"])
                    row["handle_matches"]=row["handle_distance_m"]<=1e-8
                except Exception as e:
                    row.update(error_stage=stage,error_type=type(e).__name__)
                finally:
                    if env is not None: env.close()
                result.append(row)
    out={"scope":"initialization diagnostic only, no control episodes",
         "source_sha256":hashlib.sha256(raw).hexdigest(),"records":result}
    with Path(a.output).open("x",encoding="utf-8",newline="\n") as f:
        json.dump(out,f,indent=2,sort_keys=True)
        f.write("\n")


def main():
    p=argparse.ArgumentParser()
    for name in ("libero-source","candidate-dir","config-dir","evidence","output"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    if not a.execute: p.error("Requires --execute")
    run(a)


if __name__=="__main__":
    main()
