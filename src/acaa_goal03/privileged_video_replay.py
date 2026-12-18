"""Record state-derived schematic videos of real privileged simulation replays.

No OpenGL renderer or learned video generator is used. All marks come from MuJoCo
state. These videos are illustrations of the existing development runs.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from acaa_goal03.openvla_bridge import LIBERO_COMMIT, git_head
from acaa_goal03.paired_context_common import SEEDS, SKILLS, load_protocol, sha

ROOT = Path(__file__).resolve().parents[2]
SEED = SEEDS[0]
STRIDE = 10


class Recorder:
    def __init__(self, env, writer, cv2, skill, variant, expected_stable):
        self.wrapped, self.writer, self.cv2 = env, writer, cv2
        self.skill, self.variant, self.expected_stable = skill, variant, expected_stable
        self.steps = self.frames = 0
        self.stable_checked = False
        self.bounds = None
        self.trail = []

    def __getattr__(self, name):
        return getattr(self.wrapped, name)

    def reset(self):
        self.steps = 0
        return self.wrapped.reset()

    def markers(self):
        from acaa_goal03.physics_cross_skill_v4 import DRAWERS, PUSH_REGIONS
        from acaa_goal03.physics_oracle_v6 import eef_position, position
        core = self.wrapped.env
        data, model = core.sim.data, core.sim.model
        marks = {"eef": eef_position(core).copy()}
        if self.skill == "pick":
            marks["object"] = position(core, "akita_black_bowl_1")
            marks["goal0"] = position(core, "plate_1")
            marks["goal1"] = position(core, "main_table_goal_drop_region")
        elif self.skill == "drawer":
            for i, (_, geom) in enumerate(DRAWERS):
                marks["goal" + str(i)] = data.geom_xpos[model.geom_name2id("wooden_cabinet_1_" + geom)].copy()
            marks["object"] = marks["goal" + str(self.variant)].copy()
        else:
            marks["object"] = position(core, "plate_1")
            for i, region in enumerate(PUSH_REGIONS):
                marks["goal" + str(i)] = data.get_site_xpos(region).copy()
        return marks

    def frame(self):
        import numpy as np
        cv2 = self.cv2
        marks = self.markers()
        if self.bounds is None:
            xy = np.array([v[:2] for v in marks.values()])
            center = (xy.max(axis=0) + xy.min(axis=0)) / 2
            span = max(float(np.ptp(xy[:, 0])), float(np.ptp(xy[:, 1])), .25) + .20
            self.bounds = center, span
        center, span = self.bounds
        canvas = np.full((480, 720, 3), 25, dtype=np.uint8)
        def point(xy):
            p = (np.asarray(xy[:2]) - center) / span
            return (int(np.clip(245 + 390 * p[0], 16, 474)),
                    int(np.clip(244 - 390 * p[1], 32, 456)))
        def text(s, xy, color=(220, 220, 220), scale=.49):
            cv2.putText(canvas, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (15, 30), (475, 458), (75, 75, 75), 1)
        cv2.line(canvas, (490, 12), (490, 466), (75, 75, 75), 1)
        text("MuJoCo state | XY (schematic)", (20, 22))
        self.trail.append(point(marks["eef"]))
        for a, b in zip(self.trail, self.trail[1:]):
            cv2.line(canvas, a, b, (85, 135, 180), 1, cv2.LINE_AA)
        colors = {"eef": (80, 195, 255), "object": (100, 235, 120),
                  "goal0": (235, 170, 80), "goal1": (195, 125, 225)}
        for key in ("goal0", "goal1", "object", "eef"):
            xy = point(marks[key])
            cv2.circle(canvas, xy, 7 if key.startswith("goal") else 5, colors[key], 2, cv2.LINE_AA)
        text(f"{self.skill} | goal {self.variant}", (505, 35), scale=.50)
        text("Privileged replay", (505, 60), scale=.46)
        text(f"Step {self.steps}", (505, 85), scale=.46)
        for i, key in enumerate(("eef", "object", "goal0", "goal1")):
            y = 125 + i * 65
            text(key, (505, y), colors[key])
            text("z %.3f m" % float(marks[key][2]), (505, y + 22), scale=.43)
        text("World XY, metres", (20, 477), scale=.43)
        self.writer.write(canvas)
        self.frames += 1

    def step(self, action):
        result = self.wrapped.step(action)
        self.steps += 1
        if self.steps == 10:
            if sha(self.wrapped.get_sim_state().tobytes()) != self.expected_stable:
                raise ValueError("Replay stabilization differs from capture")
            self.stable_checked = True
        if self.steps == 1 or self.steps % STRIDE == 0:
            self.frame()
        return result


def main():
    p = argparse.ArgumentParser()
    for name in ("libero-source", "candidate-dir", "config-dir", "capture-dir", "output-dir"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if not a.execute:
        p.error("Video recording requires --execute")
    load_protocol(ROOT)
    doc = json.loads((ROOT / "research/goal03_language/PRIVILEGED_VIDEO_PROTOCOL.json").read_text(encoding="utf-8"))
    for name, digest in doc["sha256_lf"].items():
        if sha((ROOT / name).read_text(encoding="utf-8-sig").encode()) != digest:
            raise ValueError("Frozen source changed: " + name)
    source, config, capture, output = (Path(x).resolve() for x in
        (a.libero_source, a.config_dir, a.capture_dir, a.output_dir))
    if os.name == "nt" and any(x.drive.upper() != "D:" for x in (config, output)):
        raise ValueError("Outputs must be on D:")
    if git_head(source) != LIBERO_COMMIT or config.exists() or output.exists():
        raise ValueError("Pinned source and fresh directories required")
    if sha((capture / "capture.jsonl").read_bytes()) != doc["capture_sha256"]:
        raise ValueError("Capture changed")
    original = ROOT / "research/goal03_language/runs/g03_20261219_paired_context_physics_001.jsonl"
    if sha(original.read_bytes()) != doc["physical_reference_sha256"]:
        raise ValueError("Physical reference changed")
    rows = [json.loads(x) for x in (capture / "capture.jsonl").read_text(encoding="utf-8").splitlines()][1:]
    pairs = {(r["skill"], r["seed"]): r for r in rows}
    config.mkdir(parents=True)
    output.mkdir(parents=True)
    base = source / "libero" / "libero"
    (config / "config.yaml").write_text(json.dumps({
        "benchmark_root": str(base), "bddl_files": str(base / "bddl_files"),
        "init_states": str(base / "init_files"), "assets": str(base / "assets"),
        "datasets": str(config / "unused_datasets")}), encoding="utf-8")
    os.environ.update(LIBERO_CONFIG_PATH=str(config), CUDA_VISIBLE_DEVICES="",
                      MUJOCO_GL="disable", PYTHONDONTWRITEBYTECODE="1")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source))
    import cv2
    import numpy as np
    from libero.libero.envs.env_wrapper import ControlEnv
    from acaa_goal03.physics_cross_skill_v4 import controlled, derived_pairs
    from acaa_goal03.physics_oracle_v6 import episode
    registry = json.loads((ROOT / "research/goal03_language/candidate_registry.json").read_text(encoding="utf-8-sig"))
    definitions = derived_pairs(source, config, registry, a.candidate_dir)
    with (output / "recording.jsonl").open("x", encoding="utf-8", newline="\n") as out:
        def write(row):
            out.write(json.dumps(row, sort_keys=True) + "\n")
            out.flush()
        write({"type": "session", "seed": SEED, "stride": STRIDE, "fps": 2,
               "scope": "State-derived schematic, privileged replay, no learned S1",
               "libero_commit": LIBERO_COMMIT})
        for skill in SKILLS:
            record = pairs[skill, SEED]
            paths, goals = definitions[skill]
            for variant in (0, 1):
                start = time.perf_counter()
                row = {"type": "replay", "skill": skill, "seed": SEED, "variant": variant}
                env = writer = None
                try:
                    if not record["pair_valid"]:
                        raise ValueError("Invalid capture")
                    if [sha(p.read_text(encoding="utf-8").encode()) for p in paths] != record["bddl_sha256_lf"]:
                        raise ValueError("BDDL mismatch")
                    state = np.load(capture / record["state_file"], allow_pickle=False)
                    if sha(state.tobytes()) != record["state_sha256"]:
                        raise ValueError("State mismatch")
                    np.random.seed(SEED)
                    env = ControlEnv(bddl_file_name=str(paths[variant]), use_camera_obs=False,
                                     has_offscreen_renderer=False, has_renderer=False)
                    env.seed(0)
                    env.reset()
                    env.set_init_state(state)
                    video = output / (skill + "_v" + str(variant) + ".mp4")
                    if video.exists():
                        raise FileExistsError(video)
                    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 2, (720, 480))
                    if not writer.isOpened():
                        raise RuntimeError("MP4 encoder unavailable")
                    recorder = Recorder(env, writer, cv2, skill, variant,
                                        record["variants"][variant]["stabilized_state_sha256"])
                    result = (episode(recorder, state, goals[variant], goals[1 - variant], np)
                              if skill == "pick" else controlled(recorder, skill, variant, goals, np))
                    if recorder.steps % STRIDE:
                        recorder.frame()
                    writer.release()
                    writer = None
                    if not recorder.stable_checked:
                        raise ValueError("Stabilization was not checked")
                    row.update(status="completed", result=result, frames=recorder.frames,
                               video=video.name, video_sha256=sha(video.read_bytes()))
                except Exception as exc:
                    row.update(status="error", error_type=type(exc).__name__, error=str(exc))
                finally:
                    if writer is not None:
                        writer.release()
                    if env is not None:
                        env.close()
                row["seconds"] = time.perf_counter() - start
                write(row)


if __name__ == "__main__":
    main()
