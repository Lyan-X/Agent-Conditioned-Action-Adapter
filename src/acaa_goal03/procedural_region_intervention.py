"""Post hoc in-memory intervention on one failed region predicate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from .context_runtime import bddl_paths
from .initial_relations import audit_initial
from .oft_component_audit import upstream_function, verify_sources
from .openvla_bridge import LIBERO_COMMIT, git_head
from .procedural_context_capture import check_protocol
from .procedural_geometry_diagnosis import components

ROOT=Path(__file__).resolve().parents[2]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p=argparse.ArgumentParser()
    for name in ("upstream","libero","candidate-dir","registry","capture-dir","geometry",
                 "protocol","config-dir","output"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    if not a.execute:p.error("Explicit execution required")
    plan,plan_hash=check_protocol(a.protocol)
    capture=Path(a.capture_dir)
    raw=(capture/"manifest.json").read_bytes()
    geom_raw=Path(a.geometry).read_bytes()
    if sha(raw)!=plan["capture_sha256"] or sha(geom_raw)!=plan["geometry_sha256"]:
        raise ValueError("Changed retained evidence")
    manifest,geometry=json.loads(raw),json.loads(geom_raw)
    row=next(r for r in manifest["records"] if r["task"]==plan["task"])
    prior=next(r for r in geometry["records"] if r["task"]==plan["task"])
    predicate=plan["predicate"]
    if row["pair_valid"] or predicate!=prior["targets"][0]["predicate"] or prior["targets"][0]["native"]:
        raise ValueError("Unexpected diagnostic target")
    item=row["state"]
    if Path(item["file"]).name!=item["file"] or sha((capture/item["file"]).read_bytes())!=item["sha256"]:
        raise ValueError("Changed retained state")
    upstream,libero,config,output=(Path(x).resolve() for x in (a.upstream,a.libero,a.config_dir,a.output))
    if git_head(libero)!=LIBERO_COMMIT or config.exists() or output.exists():
        raise ValueError("Pinned source and fresh output paths required")
    if os.name=="nt" and any(p.drive.upper()!="D:" for p in (config,output)):
        raise ValueError("Windows outputs must be on D:")
    verify_sources(upstream,("experiments/robot/libero/libero_utils.py",))
    registry=json.loads(Path(a.registry).read_text(encoding="utf-8-sig"))
    paths,_=bddl_paths(registry,a.candidate_dir,plan["task"])
    config.mkdir(parents=True)
    base=libero/"libero/libero"
    (config/"config.yaml").write_text(json.dumps({"benchmark_root":str(base),"bddl_files":str(base/"bddl_files"),
        "init_states":str(base/"init_files"),"assets":str(base/"assets"),"datasets":str(config/"unused")}),encoding="utf8")
    os.environ.update(LIBERO_CONFIG_PATH=str(config),CUDA_VISIBLE_DEVICES="",MUJOCO_GL="glfw",
        MPLCONFIGDIR=str(config/"mpl"),XDG_CACHE_HOME=str(config/"xdg"))
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(libero))
    import numpy as np
    from libero.libero.envs import OffScreenRenderEnv
    dummy=upstream_function(upstream/"experiments/robot/libero/libero_utils.py","get_libero_dummy_action",{})
    state=np.load(capture/item["file"],allow_pickle=False)
    if sha(state.tobytes())!=item["array_sha256"]:raise ValueError("Changed state array")
    results=[]
    for cond in plan["conditions"]:
        np.random.seed(row["seed"])
        env=OffScreenRenderEnv(bddl_file_name=str(paths[0]),camera_heights=256,camera_widths=256)
        try:
            np.random.seed(row["seed"]);env.seed(0);env.reset();env.set_init_state(state)
            def settle():
                for _ in range(plan["wait_steps"]):
                    _,_,done,_=env.step(dummy("openvla"))
                    if done:raise ValueError("Terminated during stabilization")
            settle()
            core=env.env
            before=components(core,predicate,np)
            if not before["native"] is False or not before["reconstruction_matches_native"]:
                raise ValueError("Unexpected baseline predicate")
            support=core.object_states_dict[predicate[2]]
            target=core.get_object(predicate[1])
            if support.object_state_type!="site" or len(target.joints)!=1:raise ValueError("Expected a site and one free joint")
            mat=np.asarray(core.sim.data.get_site_xmat(support.object_name)).reshape(3,3)
            desired=np.asarray(cond["native_delta"],dtype=float)
            world=mat.T @ desired
            joint=target.joints[0]
            qpos=np.asarray(core.sim.data.get_joint_qpos(joint)).copy()
            if qpos.shape!=(7,):raise ValueError("Expected a free joint")
            qpos[:3]+=world
            core.sim.data.set_joint_qpos(joint,qpos)
            core.sim.forward()
            immediate=components(core,predicate,np)
            settle()
            after=components(core,predicate,np)
            results.append({"condition":cond["name"],"native_delta_requested":cond["native_delta"],
                "world_delta_requested":[float(x) for x in world],"before":before,"immediate":immediate,
                "after":after,"initial_relations_after":audit_initial(core),
                "state_sha256_after":sha(env.get_sim_state().tobytes())})
        finally:env.close()
    result={"scope":"post_hoc_in_memory_intervention_only","protocol_sha256":plan_hash,
            "geometry_sha256":sha(geom_raw),"capture_sha256":sha(raw),"task":plan["task"],"records":results}
    with output.open("x",encoding="utf8",newline="\n") as f:json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    print("Completed",len(results),"in-memory conditions",flush=True)


if __name__=="__main__":
    main()
