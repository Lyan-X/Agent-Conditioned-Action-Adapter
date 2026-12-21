"""Record one real simulator rollout for a selected development handoff.

This is a demonstration replay. Its result is excluded from study statistics.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from . import fast_rua, openvla_bridge as bridge, verified_openvla_nvidia
from .context_runtime import canonical_json_hash
from .paired_sim import run_exclusive

S2_SHA = "5ea655facd008d45ecad8f6b88020d7fb1eba064f90329877c12cc002e0ed87b"
CAPTURE_SHA = "10829fdbf0dce891829af617775e243ed4db7cdc6bf9315249dcbde0737d854d"
STATE_SHA = "5a8f40221c0b59dfaa1061b36a49d4b10b0b47ffb82a1ac0b10080a2aa466ec4"
GOALS = (["open", "wooden_cabinet_1_middle_region"], ["open", "wooden_cabinet_1_top_region"])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def policy_text(text):
    clean = " ".join(text.split())
    if re.fullmatch(r"open the (?:middle|top) drawer of the (?:wooden )?cabinet[.!?]?", clean, re.I):
        return clean.lower().rstrip(".!?")
    return text


def inputs(capture_path, s2_path):
    capture_raw, s2_raw = Path(capture_path).read_bytes(), Path(s2_path).read_bytes()
    if sha(capture_raw) != CAPTURE_SHA or sha(s2_raw) != S2_SHA:
        raise ValueError("Unexpected demonstration inputs")
    capture = json.loads(capture_raw)
    rows = [json.loads(s) for s in s2_raw.decode().splitlines() if s.strip()]
    session = rows[0]
    if (session.get("model_revision") != fast_rua.MODEL_REVISION or
        session.get("model_sha256") != fast_rua.MODEL_SHA256 or
        session.get("manifest_sha256") != canonical_json_hash(capture)):
        raise ValueError("Unexpected demonstration agent")
    chosen = [r for r in rows[1:] if (r.get("family"), r.get("variant")) == ("C5", 0)]
    if len(chosen) != 1 or chosen[0].get("status") != "completed" or chosen[0].get("arm") != "G+":
        raise ValueError("Unexpected demonstration case")
    text = chosen[0]["final_text"]
    if policy_text(text) != "open the middle drawer of the wooden cabinet":
        raise ValueError("Unexpected demonstration instruction")
    return capture, text


class Recorder(bridge.TraceEnv):
    def __init__(self, env, encoder, rgb_sha):
        super().__init__(env)
        self.encoder, self.rgb_sha = encoder, rgb_sha
        self.count, self.frames = 0, 0

    def set_init_state(self, state):
        self.count = 0
        return self.env.set_init_state(state)

    def step(self, action):
        import numpy as np
        result = super().step(action)
        self.count += 1
        if self.count >= 10 and (self.count-10) % 2 == 0:
            rgb = np.ascontiguousarray(result[0]["agentview_image"][::-1, ::-1])
            if rgb.shape != (256,256,3) or rgb.dtype != np.uint8:
                raise ValueError("Unexpected video frame")
            if self.count == 10 and sha(rgb.tobytes()) != self.rgb_sha:
                raise ValueError("Demonstration observation changed")
            self.encoder.stdin.write(rgb.tobytes())
            self.frames += 1
        return result


def main():
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for name in ("demo-capture","demo-s2","demo-video","demo-result","project-root","libero-source","output",
                 "peer-project-root","overlay","upstream","transformers-source","checkpoint","lock"):
        p.add_argument("--"+name)
    for name in ("reserved-bytes","gpu-index","egl-index"):
        p.add_argument("--"+name, type=int)
    p.add_argument("--reserved-uuid", action="append", default=[])
    p.add_argument("--execute", action="store_true")
    args, rest = p.parse_known_args()
    if not args.execute: p.error("An authorized allocation is required")
    capture, text = inputs(args.demo_capture, args.demo_s2)
    root = Path(args.project_root).resolve(strict=True)
    video, result = Path(args.demo_video).resolve(), Path(args.demo_result).resolve()
    if any(root not in p.parents or p.exists() for p in (video,result)) or video == result:
        raise ValueError("Fresh project-owned outputs required")
    original, old_argv = bridge.run_thin, sys.argv
    called = False
    def run(cfg, env, state, native_text, prepare, infer, process, dummy, max_steps):
        nonlocal called
        if called or native_text.strip().lower() != "open the middle drawer of the cabinet" or sha(state.tobytes()) != STATE_SHA:
            raise ValueError("Unexpected demonstration state")
        called = True
        base = env.env if isinstance(env, bridge.TraceEnv) else env
        enc = subprocess.Popen(["ffmpeg","-nostdin","-loglevel","error","-n","-f","rawvideo",
            "-pix_fmt","rgb24","-s","256x256","-r","10","-i","-","-an","-c:v","libx264",
            "-pix_fmt","yuv420p","-movflags","+faststart",str(video)], stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        recorder = Recorder(base, enc, capture["rgb_sha256"])
        try:
            outcome = run_exclusive(cfg, recorder, state, policy_text(text), GOALS[0], GOALS[1],
                prepare, infer, process, dummy, max_steps, evaluate=base.env._eval_predicate)
        finally:
            enc.stdin.close()
            error = enc.stderr.read()
            status = enc.wait()
        if status or not video.is_file() or not recorder.frames:
            raise RuntimeError("Video encoding failed")
        record = {"scope":"Selected development demonstration, excluded from study statistics",
            "family":"C5","variant":0,"source_text":text,"policy_text":policy_text(text),
            "video_sha256":sha(video.read_bytes()),"frames":recorder.frames,"frames_per_second":10,
            "sample_every_simulation_steps":2,"capture_sha256":CAPTURE_SHA,"s2_sha256":S2_SHA,
            "outcome":{k:outcome.get(k) for k in ("success","failure","steps","first_observation_sha256")}}
        with result.open("x",encoding="utf8") as f: json.dump(record,f,indent=2,sort_keys=True); f.write("\n")
        return {"success":outcome.get("success"),"first_block":None,
                "first_observation_sha256":outcome.get("first_observation_sha256"),"inference_seconds":0.0}
    forwarded = [*rest,"--upstream",args.upstream,"--transformers-source",args.transformers_source,
        "--checkpoint",args.checkpoint,"--lock",args.lock,"--overlay",args.overlay,
        "--libero-source",args.libero_source,"--output",args.output,
        "--project-root",args.project_root,"--peer-project-root",args.peer_project_root,
        "--reserved-bytes",str(args.reserved_bytes),"--gpu-index",str(args.gpu_index),
        "--egl-index",str(args.egl_index),"--execute",
        *sum((["--reserved-uuid",u] for u in args.reserved_uuid),[])]
    try:
        bridge.run_thin, sys.argv = run, [old_argv[0],*forwarded]
        verified_openvla_nvidia.main()
    finally:
        bridge.run_thin, sys.argv = original, old_argv


if __name__ == "__main__":
    main()
