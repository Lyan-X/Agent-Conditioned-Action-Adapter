"""Decompose native target On predicates in retained procedural states only."""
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

ROOT = Path(__file__).resolve().parents[2]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def components(core, predicate, np):
    native = bool(core._eval_predicate(predicate))
    result = {"predicate":predicate, "native":native}
    if predicate[0].lower() != "on" or len(predicate) != 3:
        return dict(result, decomposition="unsupported")
    target = core.object_states_dict[predicate[1]]
    support = core.object_states_dict[predicate[2]]
    kind = support.object_state_type
    result["support_type"] = kind
    pos = core.sim.data.body_xpos[core.obj_body_id[target.object_name]]
    result["target_body_position"] = [float(x) for x in pos]
    if kind == "site":
        site = core.object_sites_dict[support.object_name]
        if not hasattr(site, "under"):
            return dict(result, decomposition="site_without_under")
        center = core.sim.data.get_site_xpos(support.object_name)
        mat = np.asarray(core.sim.data.get_site_xmat(support.object_name)).reshape(3, 3)
        delta = mat @ (pos - center)
        size = np.asarray(site.size)
        xy = bool(np.all(np.abs(delta[:2]) < size[:2]))
        z = bool(size[2] - 0.005 < delta[2] < size[2] + 0.10)
        under = bool(site.under(center, mat, pos))
        parent = core.get_object(support.parent_name)
        contact = True if parent is None else bool(core.check_contact(parent, core.get_object(target.object_name)))
        reconstructed = xy and z and contact
        result.update(site_center=[float(x) for x in center], site_size=[float(x) for x in size],
            native_frame_delta=[float(x) for x in delta], xy_inside=xy, z_inside=z,
            native_under=under, parent_contact=contact, reconstructed=reconstructed,
            reconstruction_matches_native=bool(reconstructed == native))
    elif kind == "object":
        center = core.sim.data.body_xpos[core.obj_body_id[support.object_name]]
        z_order = bool(center[2] <= pos[2])
        contact = bool(support.check_contact(target))
        distance = float(np.linalg.norm(center[:2] - pos[:2]))
        reconstructed = z_order and contact and distance < 0.03
        result.update(support_body_position=[float(x) for x in center], z_order=z_order,
            contact=contact, xy_distance=distance, reconstructed=reconstructed,
            reconstruction_matches_native=bool(reconstructed == native))
    else:
        result["decomposition"] = "unsupported"
    return result


def main():
    p=argparse.ArgumentParser()
    for name in ("upstream","libero","candidate-dir","registry","capture-dir","diagnosis-dir",
                 "protocol","config-dir","output"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    if not a.execute:
        p.error("Explicit execution required")
    plan, protocol_hash=check_protocol(a.protocol)
    capture=Path(a.capture_dir)
    capture_raw=(capture/"manifest.json").read_bytes()
    diag_raw=(Path(a.diagnosis_dir)/"diagnosis.json").read_bytes()
    if sha(capture_raw)!=plan["capture_sha256"] or sha(diag_raw)!=plan["diagnosis_sha256"]:
        raise ValueError("Changed retained evidence")
    manifest,diagnosis=json.loads(capture_raw),json.loads(diag_raw)
    if manifest["official_initial_states_opened"] or [r["task"] for r in manifest["records"]]!=plan["tasks"]:
        raise ValueError("Unexpected capture scope")
    upstream,libero,config,output=(Path(x).resolve() for x in (a.upstream,a.libero,a.config_dir,a.output))
    if git_head(libero)!=LIBERO_COMMIT or config.exists() or output.exists():
        raise ValueError("Pinned source and fresh paths required")
    if os.name=="nt" and any(x.drive.upper()!="D:" for x in (config,output)):
        raise ValueError("Windows outputs must be on D:")
    verify_sources(upstream,("experiments/robot/libero/libero_utils.py",))
    registry=json.loads(Path(a.registry).read_text(encoding="utf-8-sig"))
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
    results=[]
    for row, prior in zip(manifest["records"],diagnosis["records"]):
        if row["task"]!=prior["task"]:
            raise ValueError("Diagnosis order mismatch")
        item=row["state"]
        if Path(item["file"]).name!=item["file"] or sha((capture/item["file"]).read_bytes())!=item["sha256"]:
            raise ValueError("Changed retained state")
        state=np.load(capture/item["file"],allow_pickle=False)
        if sha(state.tobytes())!=item["array_sha256"]:
            raise ValueError("Changed state array")
        paths,goals=bddl_paths(registry,a.candidate_dir,row["task"])
        np.random.seed(row["seed"])
        env=OffScreenRenderEnv(bddl_file_name=str(paths[0]),camera_heights=256,camera_widths=256)
        try:
            np.random.seed(row["seed"]); env.seed(0); env.reset(); env.set_init_state(state)
            for _ in range(plan["wait_steps"]):
                _,_,done,_=env.step(dummy("openvla"))
                if done:raise ValueError("Terminated during stabilization")
            if sha(env.get_sim_state().tobytes())!=prior["stabilized_state_sha256"]:
                raise ValueError("Stabilized replay differs")
            audit=audit_initial(env.env)
            target_rows=[]
            for goal in goals:
                matches=[r["predicate"] for r in audit if len(r["predicate"])>=2 and r["predicate"][1]==goal[1]]
                if len(matches)!=1:raise ValueError("Ambiguous target initial predicate")
                result=components(env.env,matches[0],np)
                old=[r["value"] for r in prior["after"]["relations"] if r["predicate"]==matches[0]]
                if old!=[result["native"]]:raise ValueError("Native predicate replay differs")
                target_rows.append(result)
            results.append({"task":row["task"],"original_pair_valid":row["pair_valid"],"targets":target_rows})
        finally:
            env.close()
    result={"scope":"post_failure_geometry_decomposition","protocol_sha256":protocol_hash,
            "capture_sha256":sha(capture_raw),"diagnosis_sha256":sha(diag_raw),"records":results}
    with output.open("x",encoding="utf8",newline="\n") as f:
        json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    print("Decomposed",len(results),"retained layouts",flush=True)


if __name__=="__main__":
    main()
