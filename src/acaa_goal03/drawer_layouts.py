"""CPU-only drawer feasibility with preregistered cabinet translations."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "research/goal03_language/DRAWER_LAYOUT_PROTOCOL.json"
OFFSETS = ((-.09, 0), (-.06, 0), (-.03, 0), (.03, 0), (.06, 0), (.09, 0),
           (0, -.035), (0, .035))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def translated_cabinet(text, dx, dy):
    pattern = r"(\(cabinet_region\s*\(:target\s+main_table\)\s*\(:ranges\s*\(\s*\()([^)]*)(\))"
    matches = list(re.finditer(pattern, text))
    if len(matches) != 1:
        raise ValueError("Expected one cabinet placement range")
    match = matches[0]
    values = list(map(float, match.group(2).split()))
    if len(values) != 4:
        raise ValueError("Expected two range corners")
    shifted = [v + (dx if i % 2 == 0 else dy) for i,v in enumerate(values)]
    return text[:match.start(2)] + " ".join(f"{v:.9f}" for v in shifted) + text[match.end(2):]


def load_protocol():
    p = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if p["offsets_m"] != [list(x) for x in OFFSETS] or p["seed"] != 7711001:
        raise ValueError("Unexpected layout lock")
    for name, expected in p["source_sha256_lf"].items():
        path = (ROOT/name).resolve()
        if ROOT not in path.parents or sha(path.read_text(encoding="utf-8-sig").encode()) != expected:
            raise ValueError("Locked source changed: " + name)
    return p


def run(a, protocol):
    if not a.execute:
        raise ValueError("Execution requires --execute")
    config, out = Path(a.config_dir).resolve(), Path(a.output_dir).resolve()
    if os.name == "nt" and any(p.drive.upper() != "D:" for p in (config,out)):
        raise ValueError("Windows outputs must remain on D:")
    if config.exists() or out.exists() or config == out or config in out.parents or out in config.parents:
        raise FileExistsError("Distinct new output and configuration paths required")
    from acaa_goal03.physics_skill_probe import setup, create_env
    from acaa_goal03.physics_cross_skill_v4 import derived_pairs, controlled
    ControlEnv, np = setup(a.libero_source, config)
    registry = json.loads((ROOT/"research/goal03_language/candidate_registry.json").read_text(encoding="utf-8-sig"))
    pairs = derived_pairs(a.libero_source, config, registry, a.candidate_dir)
    base_paths, goals = pairs["drawer"]
    base = [p.read_text(encoding="utf-8") for p in base_paths]
    out.mkdir(parents=True)
    records = []
    def handle(env):
        core = env.env
        gid = core.sim.model.geom_name2id("wooden_cabinet_1_g29")
        return core.sim.data.geom_xpos[gid].copy()
    def stabilize(env):
        for _ in range(10):
            _, _, done, _ = env.step([0,0,0,0,0,0,-1])
            if done:
                raise ValueError("Stabilization terminated")
    def newfile(path, text):
        with path.open("x",encoding="utf-8",newline="\n") as f:
            f.write(text)
    with (out/"records.jsonl").open("x",encoding="utf-8",newline="\n") as stream:
        def write(row):
            stream.write(json.dumps(row,sort_keys=True)+"\n")
            stream.flush()
        write({"type":"session","scope":"privileged CPU drawer layout feasibility",
               "protocol_sha256":sha(PROTOCOL.read_bytes()),"seed":protocol["seed"],
               "official_initial_states_opened":False,"camera_rendering":False})
        env = None
        try:
            env = create_env(ControlEnv,np,base_paths[0],protocol["seed"])
            stabilize(env)
            baseline = handle(env)
        finally:
            if env is not None: env.close()
        write({"type":"baseline_geometry","handle":baseline.tolist()})
        for index,(dx,dy) in enumerate(OFFSETS):
            record={"type":"geometry","layout":index,"offset_m":[dx,dy]}
            env=None
            try:
                paths=[]
                for variant in (0,1):
                    text=translated_cabinet(base[variant],dx,dy)
                    path=config/("layout_"+str(index)+"_v"+str(variant)+".bddl")
                    newfile(path,text)
                    paths.append(path)
                record["bddl_sha256_lf"]=[sha(p.read_text(encoding="utf-8").encode()) for p in paths]
                from acaa_goal03.libero_cases import physical_hash
                if len({physical_hash(p.read_text(encoding="utf-8")) for p in paths}) != 1:
                    raise ValueError("Physical definitions differ")
                env=create_env(ControlEnv,np,paths[0],protocol["seed"])
                state=env.get_sim_state().copy()
                with (out/("state_"+str(index)+".npy")).open("xb") as f:
                    np.save(f,state,allow_pickle=False)
                record["state_sha256"]=sha(state.tobytes())
                record["state_file_sha256"]=sha((out/("state_"+str(index)+".npy")).read_bytes())
                stabilize(env)
                record["handle"]=handle(env).tolist()
                record["initial_goals"]=[bool(env.env._eval_predicate(g)) for g in goals]
                if any(record["initial_goals"]): raise ValueError("Goal already holds")
                record["status"]="valid"
                records.append((record,paths))
            except Exception as e:
                record.update(status="error",error_type=type(e).__name__)
            finally:
                if env is not None: env.close()
            write(record)
        valid=len(records)==len(OFFSETS)
        points=[r["handle"] for r,_ in records]
        distances=[math.dist(x,y) for i,x in enumerate(points) for y in points[i+1:]]
        baseline_distances=[math.dist(x,baseline.tolist()) for x in points]
        gate=valid and min(distances,default=0)>=.001 and min(baseline_distances,default=0)>=.001
        write({"type":"geometry_gate","passed":gate,
               "minimum_separation_m":min(distances,default=None),
               "minimum_baseline_distance_m":min(baseline_distances,default=None)})
        if not gate:
            write({"type":"end","status":"geometry_failed","episodes":0})
            return
        for record,paths in records:
            index=record["layout"]
            state=np.load(out/("state_"+str(index)+".npy"),allow_pickle=False)
            if sha(state.tobytes()) != record["state_sha256"]:
                raise ValueError("State hash mismatch")
            for variant in (0,1):
                start=time.perf_counter()
                row={"type":"episode","layout":index,"variant":variant,
                     "state_sha256":record["state_sha256"]}
                env=None
                try:
                    env=create_env(ControlEnv,np,paths[variant],protocol["seed"])
                    env.seed(0)
                    env.reset()
                    env.set_init_state(state)
                    if sha(env.get_sim_state().tobytes()) != record["state_sha256"]:
                        raise ValueError("Restored state mismatch")
                    stabilize(env)
                    if math.dist(handle(env).tolist(),record["handle"])>1e-8:
                        raise ValueError("Stabilized geometry mismatch")
                    env.seed(0)
                    env.reset()
                    env.set_init_state(state)
                    row.update(controlled(env,"drawer",variant,goals,np),status="completed")
                except Exception as e:
                    row.update(status="error",success=False,error_type=type(e).__name__)
                finally:
                    if env is not None: env.close()
                row["seconds"]=time.perf_counter()-start
                write(row)
        write({"type":"end","status":"completed","episodes":2*len(records)})


def main():
    p=argparse.ArgumentParser()
    for name in ("libero-source","candidate-dir","config-dir","output-dir"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    run(a,load_protocol())


if __name__=="__main__":
    main()
