"""Instrument a failed CPU parity task in both execution orders."""
import argparse
from collections import deque
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
import types

from .oft_component_audit import SOURCE_FILES, load_upstream_components, upstream_function, verify_sources
from .oft_loop_integration import FILES as LOOP_FILES
from .oft_preprocess import checked_assets, official_template
from .oft_synthetic_integration import EXTRA_SOURCE, namespace
from .openvla_bridge import (LIBERO_COMMIT, TokenAuditProcessor, TraceEnv, compare_traces,
                             git_head, observation_hash, run_official, run_thin)

ROOT=Path(__file__).resolve().parents[2]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def protocol_data(path):
    raw=Path(path).read_bytes()
    plan=json.loads(raw)
    for name,expected in plan["source_sha256_lf"].items():
        p=(ROOT/name).resolve()
        if ROOT not in p.parents or sha(p.read_text(encoding="utf-8-sig").encode())!=expected:
            raise ValueError("Changed registered source: "+name)
    if [x["task_id"] for x in plan["tasks"]]!=[2]:
        raise ValueError("Unexpected task list")
    return plan,sha(raw)


def main():
    p=argparse.ArgumentParser()
    for name in ("upstream","libero","sim-site","assets","lock","protocol","work-dir","output"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    if not a.execute:p.error("CPU smoke requires --execute")
    plan,protocol_sha=protocol_data(a.protocol)
    if sha((ROOT/plan["failed_run"]).read_bytes())!=plan["failed_run_sha256"]:raise ValueError("Changed failed run")
    upstream,libero,sim_site,assets,work,output=(Path(x).resolve() for x in
        (a.upstream,a.libero,a.sim_site,a.assets,a.work_dir,a.output))
    if work.exists() or output.exists() or git_head(libero)!=LIBERO_COMMIT or not sim_site.is_dir():
        raise ValueError("Fresh paths and pinned source required")
    if os.name=="nt" and any(x.drive.upper()!="D:" for x in (work,output)):
        raise ValueError("Windows outputs must be on D:")
    sources=verify_sources(upstream,tuple(dict.fromkeys(SOURCE_FILES+LOOP_FILES+EXTRA_SOURCE)))
    official_template(upstream)
    lock=json.loads(Path(a.lock).read_text(encoding="utf-8-sig"))
    asset_hashes=checked_assets(assets,lock)
    work.mkdir(parents=True)
    config=work/"libero";config.mkdir()
    base=libero/"libero/libero"
    (config/"config.yaml").write_text(json.dumps({"benchmark_root":str(base),"bddl_files":str(base/"bddl_files"),
        "init_states":str(base/"init_files"),"assets":str(base/"assets"),"datasets":str(work/"unused")}),encoding="utf8")
    os.environ.update(LIBERO_CONFIG_PATH=str(config),CUDA_VISIBLE_DEVICES="",MUJOCO_GL="glfw",
        HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HOME=str(work/"hf"),
        HF_MODULES_CACHE=str(work/"modules"),TORCH_HOME=str(work/"torch"),
        MPLCONFIGDIR=str(work/"mpl"),XDG_CACHE_HOME=str(work/"xdg"),TOKENIZERS_PARALLELISM="false")
    sys.dont_write_bytecode=True
    sys.path.append(str(sim_site));sys.path.insert(0,str(libero))
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    torch.set_num_threads(1);torch.manual_seed(plan["model_seed"])
    constants,heads,projectors=load_upstream_components(upstream)
    if (constants.ROBOT_PLATFORM,constants.NUM_ACTIONS_CHUNK,constants.ACTION_DIM,constants.PROPRIO_DIM)!=("LIBERO",8,7,8):
        raise ValueError("Unexpected platform")
    for name,relative in (("prismatic.training","prismatic/training"),
                          ("prismatic.extern","prismatic/extern"),("prismatic.extern.hf","prismatic/extern/hf")):
        namespace(name,upstream/relative)
    model_code=importlib.import_module("prismatic.extern.hf.modeling_prismatic")
    config_code=importlib.import_module("prismatic.extern.hf.configuration_prismatic")
    config=json.loads((assets/"config.json").read_text(encoding="utf8"))
    stats=json.loads((assets/"dataset_statistics.json").read_text(encoding="utf8"))
    tiny={"model_type":"llama","hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,
          "num_attention_heads":4,"num_key_value_heads":4,"vocab_size":32064,
          "max_position_embeddings":2048,"pad_token_id":32000}
    mc=config_code.OpenVLAConfig(vision_backbone_id=config["vision_backbone_id"],
        llm_backbone_id=config["llm_backbone_id"],arch_specifier=config["arch_specifier"],
        use_fused_vision_backbone=True,text_config=tiny)
    mc.timm_model_ids=["vit_tiny_patch16_224","vit_tiny_patch16_224"]
    mc.timm_override_act_layers=[None,None];mc.image_sizes=[224,224];mc._attn_implementation="eager"
    model=model_code.OpenVLAForActionPrediction(mc).to(torch.bfloat16).eval()
    model.norm_stats=stats;model.vision_backbone.set_num_images_in_input(2)
    head=heads.L1RegressionActionHead(input_dim=64,hidden_dim=64,action_dim=7).to(torch.bfloat16).eval()
    proprio=projectors.ProprioProjector(llm_dim=64,proprio_dim=8).to(torch.bfloat16).eval()
    processor=TokenAuditProcessor(AutoProcessor.from_pretrained(str(assets),trust_remote_code=True,local_files_only=True))
    module=types.ModuleType("goal03_official_functions");scope=module.__dict__
    scope.update(np=np,torch=torch,Image=Image,math=math,deque=deque,DEVICE=torch.device("cpu"),
        OPENVLA_IMAGE_SIZE=224,NormalizationType=constants.NormalizationType,
        ACTION_PROPRIO_NORMALIZATION_TYPE=constants.ACTION_PROPRIO_NORMALIZATION_TYPE,
        NUM_ACTIONS_CHUNK=8,TASK_MAX_STEPS={"libero_spatial":plan["control_steps"]},log_message=lambda *a:None)
    robot=upstream/"experiments/robot/robot_utils.py"
    util=upstream/"experiments/robot/libero/libero_utils.py"
    evaluator=upstream/"experiments/robot/libero/run_libero_eval.py"
    for name in ("normalize_gripper_action","invert_gripper_action","get_action"):
        upstream_function(robot,name,scope)
    for name in ("get_libero_dummy_action","get_libero_image","get_libero_wrist_image","quat2axisangle"):
        upstream_function(util,name,scope)
    scope["resize_image_for_policy"]=lambda img,size:cv2.resize(img,(size,size),interpolation=cv2.INTER_AREA)
    for name in ("check_image_format","normalize_proprio","prepare_images_for_vla","get_vla_action"):
        upstream_function(upstream/"experiments/robot/openvla_utils.py",name,scope)
    for name in ("prepare_observation","process_action","run_episode"):
        upstream_function(evaluator,name,scope)
    cfg=types.SimpleNamespace(model_family="openvla",num_steps_wait=10,num_open_loop_steps=8,
        num_images_in_input=2,use_proprio=True,center_crop=False,unnorm_key="libero_spatial_no_noops",
        use_film=False,task_suite_name="libero_spatial")
    calls=[];snapshots=[];active=[None]
    original=scope["get_vla_action"]
    def audited(**kw):
        obs=kw["obs"]; sim=active[0].env.sim
        arrays={k:np.asarray(obs[k]).copy() for k in ("full_image","wrist_image","state")}
        arrays.update(sim_state=active[0].get_sim_state().copy(),body_pos=sim.model.body_pos.copy(),
                      body_quat=sim.model.body_quat.copy(),site_pos=sim.model.site_pos.copy(),
                      cam_pos=sim.model.cam_pos.copy(),cam_quat=sim.model.cam_quat.copy())
        snapshots.append(arrays)
        digest=observation_hash(obs)
        actions=original(**kw)
        tokens=processor.take()
        if len(tokens)!=2 or not all(t["matches_untruncated_text"] for t in tokens):
            raise ValueError("Dual-view token audit failed")
        calls.append({"observation_sha256":digest,"tokens":tokens})
        return actions
    scope["get_vla_action"]=audited
    components=(model,head,proprio,None,processor)
    suite=benchmark.get_benchmark_dict()["libero_spatial"]()
    task=plan["tasks"][0];t=suite.get_task(task["task_id"])
    bddl=base/"bddl_files"/t.problem_folder/t.bddl_file
    if t.language!=task["instruction"] or sha(bddl.read_text(encoding="utf8").encode())!=task["bddl_sha256_lf"]:
        raise ValueError("Task identity mismatch")
    seed=plan["seed_base"]+task["task_id"]
    def open_env():
        np.random.seed(seed)
        env=OffScreenRenderEnv(bddl_file_name=str(bddl),camera_heights=256,camera_widths=256)
        env.seed(seed)
        return env
    env=open_env()
    try:env.reset();state=env.get_sim_state().copy()
    finally:env.close()
    if sha(state.tobytes())!=plan["initial_state_sha256"]:raise ValueError("Original state changed")
    def diff(a,b):
        if a.shape!=b.shape or a.dtype!=b.dtype:return {"shape_match":False}
        return {"shape_match":True,"equal":bool(np.array_equal(a,b)),
                "different_elements":int(np.count_nonzero(a!=b)),
                "max_absolute_difference":float(np.max(np.abs(a.astype(np.float64)-b.astype(np.float64))))}
    records=[];pair_diffs=[]
    for order in plan["orders"]:
        pair={}
        for arm in order:
            env=open_env();active[0]=env;traced=TraceEnv(env);calls.clear();snapshots.clear()
            try:
                if arm=="B0":
                    result=run_official(module,cfg,traced,state,t.language,components,224)
                else:
                    def infer(obs,text):
                        return scope["get_action"](cfg,model,obs,text,processor=processor,action_head=head,
                            proprio_projector=proprio,noisy_action_projector=None,use_film=False)
                    result=run_thin(cfg,traced,state,t.language,lambda obs:scope["prepare_observation"](obs,224),
                        infer,scope["process_action"],scope["get_libero_dummy_action"],plan["control_steps"])
                pair[arm]=list(snapshots)
                records.append({"order":order,"arm":arm,"result":result,"queries":list(calls),
                                "trace":traced.trace,"component_hashes":[{k:sha(v.tobytes()) for k,v in x.items()} for x in snapshots],
                                "state_sha256_after":sha(state.tobytes())})
            finally:env.close()
        if len(pair["B0"])!=len(pair["B1"]):raise ValueError("Query count differs")
        pair_diffs.append({"order":order,"queries":[{k:diff(a[k],b[k]) for k in a} for a,b in zip(pair["B0"],pair["B1"])]})
    result={"scope":"post_failure_random_tiny_cpu_diagnostic","protocol_sha256":protocol_sha,
            "source_sha256":sources,"asset_sha256":asset_hashes,"initial_state_sha256":sha(state.tobytes()),
            "records":records,"paired_component_differences":pair_diffs,"pretrained_model":False}
    with output.open("x",encoding="utf8",newline="\n") as f:json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    print("Instrumented task 2 in",len(records),"arms",flush=True)


if __name__=="__main__":main()
