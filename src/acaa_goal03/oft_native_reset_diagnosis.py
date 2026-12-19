"""Diagnose the failed procedural B0/B1 reset without loading a policy."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

from .oft_component_audit import upstream_function, verify_sources
from .openvla_bridge import LIBERO_COMMIT, git_head, observation_hash

ROOT=Path(__file__).resolve().parents[2]


def sha(data):return hashlib.sha256(data).hexdigest()


def protocol_data(path):
    raw=Path(path).read_bytes()
    plan=json.loads(raw)
    for name,digest in plan["source_sha256_lf"].items():
        q=(ROOT/name).resolve()
        if ROOT not in q.parents or sha(q.read_text(encoding="utf-8-sig").encode())!=digest:
            raise ValueError("Changed registered source: "+name)
    if plan["task_id"]!=2 or plan["repeats"]!=3:
        raise ValueError("Unexpected diagnostic scope")
    return plan,sha(raw)


def main():
    p=argparse.ArgumentParser()
    for name in ("upstream","libero","sim-site","protocol","work-dir","output"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    if not a.execute:p.error("Explicit CPU diagnostic required")
    plan,protocol_sha=protocol_data(a.protocol)
    raw=(ROOT/plan["run"]).read_bytes()
    if sha(raw)!=plan["run_sha256"]:raise ValueError("Changed failed run")
    rows=[json.loads(l) for l in raw.splitlines()]
    taskrow=next(r for r in rows if r.get("type")=="task" and r["task_id"]==plan["task_id"])
    if taskrow["pass"]:raise ValueError("Expected recorded failure")
    upstream,libero,site,work,output=(Path(x).resolve() for x in
        (a.upstream,a.libero,a.sim_site,a.work_dir,a.output))
    if work.exists() or output.exists() or git_head(libero)!=LIBERO_COMMIT or not site.is_dir():
        raise ValueError("Fresh paths and pinned source required")
    if os.name=="nt" and any(x.drive.upper()!="D:" for x in (work,output)):
        raise ValueError("Windows outputs must be on D:")
    hashes=verify_sources(upstream,("experiments/robot/libero/libero_utils.py",
                                   "experiments/robot/libero/run_libero_eval.py"))
    work.mkdir(parents=True);config=work/"libero";config.mkdir()
    base=libero/"libero/libero"
    (config/"config.yaml").write_text(json.dumps({"benchmark_root":str(base),"bddl_files":str(base/"bddl_files"),
        "init_states":str(base/"init_files"),"assets":str(base/"assets"),"datasets":str(work/"unused")}),encoding="utf8")
    os.environ.update(LIBERO_CONFIG_PATH=str(config),CUDA_VISIBLE_DEVICES="",MUJOCO_GL="glfw",
        MPLCONFIGDIR=str(work/"mpl"),XDG_CACHE_HOME=str(work/"xdg"))
    sys.dont_write_bytecode=True
    sys.path.append(str(site));sys.path.insert(0,str(libero))
    import cv2
    import numpy as np
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    task=benchmark.get_benchmark_dict()["libero_spatial"]().get_task(plan["task_id"])
    bddl=base/"bddl_files"/task.problem_folder/task.bddl_file
    if sha(bddl.read_text(encoding="utf8").encode())!=plan["bddl_sha256_lf"]:
        raise ValueError("Changed task BDDL")
    scope={"np":np,"math":math}
    util=upstream/"experiments/robot/libero/libero_utils.py"
    for name in ("get_libero_dummy_action","get_libero_image","get_libero_wrist_image","quat2axisangle"):
        upstream_function(util,name,scope)
    scope["resize_image_for_policy"]=lambda img,size:cv2.resize(img,(size,size),interpolation=cv2.INTER_AREA)
    upstream_function(upstream/"experiments/robot/libero/run_libero_eval.py","prepare_observation",scope)
    seed=plan["seed"]
    def open_env(soft=False):
        np.random.seed(seed)
        env=OffScreenRenderEnv(bddl_file_name=str(bddl),camera_heights=256,camera_widths=256,hard_reset=not soft)
        env.seed(seed)
        return env
    env=open_env()
    try:env.reset();state=env.get_sim_state().copy()
    finally:env.close()
    if sha(state.tobytes())!=taskrow["initial_state_sha256"]:
        raise ValueError("Original procedural state does not reproduce")
    def snapshot(env):
        env.seed(seed);env.reset();obs=env.set_init_state(state)
        for _ in range(plan["wait_steps"]):
            obs,_,done,_=env.step(scope["get_libero_dummy_action"]("openvla"))
            if done:raise ValueError("Terminated during stabilization")
        prepared,_=scope["prepare_observation"](obs,224)
        sim=env.env.sim
        arrays={k:np.asarray(prepared[k]).copy() for k in ("full_image","wrist_image","state")}
        arrays.update(sim_state=np.asarray(env.get_sim_state()).copy(),body_pos=sim.model.body_pos.copy(),
                      body_quat=sim.model.body_quat.copy(),site_pos=sim.model.site_pos.copy(),
                      cam_pos=sim.model.cam_pos.copy(),cam_quat=sim.model.cam_quat.copy())
        return observation_hash(prepared),arrays
    def difference(a,b):
        if a.shape!=b.shape or a.dtype!=b.dtype:return {"shape_match":False}
        return {"shape_match":True,"equal":bool(np.array_equal(a,b)),
                "different_elements":int(np.count_nonzero(a!=b)),
                "max_absolute_difference":float(np.max(np.abs(a.astype(np.float64)-b.astype(np.float64)))) if a.size else 0.0}
    records=[];groups=[];started=time.perf_counter()
    for mode in plan["modes"]:
        env=None; samples=[]
        try:
            if mode!="fresh_hard":env=open_env(soft=mode=="same_soft")
            for repeat in range(plan["repeats"]):
                if mode=="fresh_hard":env=open_env()
                try:digest,arrays=snapshot(env)
                finally:
                    if mode=="fresh_hard":env.close();env=None
                samples.append((digest,arrays))
        finally:
            if env is not None:env.close()
        ref=samples[0][1]
        for i,(digest,arrays) in enumerate(samples):
            records.append({"mode":mode,"repeat":i,"observation_sha256":digest,
                "component_sha256":{k:sha(v.tobytes()) for k,v in arrays.items()},
                "differences_from_first":{k:difference(v,ref[k]) for k,v in arrays.items()}})
        groups.append({"mode":mode,"same_observation":len({x[0] for x in samples})==1,
                       "same_components":all(np.array_equal(v,ref[k]) for _,a in samples for k,v in a.items())})
    result={"scope":"post_failure_reset_diagnostic","protocol_sha256":protocol_sha,"run_sha256":sha(raw),
        "initial_state_sha256":sha(state.tobytes()),"source_sha256":hashes,
        "original_observations":{k:v["result"]["first_observation_sha256"] for k,v in taskrow["arms"].items()},
        "groups":groups,"records":records,"seconds":time.perf_counter()-started,"model_loaded":False,
        "official_initial_states_opened":False}
    with output.open("x",encoding="utf8",newline="\n") as f:json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    print("Reset diagnosis:",json.dumps(groups),flush=True)


if __name__=="__main__":main()
