"""Privileged-state scripted demonstrations for paired LIBERO tasks.

The controller uses simulator object poses. These poses are used only by the
expert and evaluator. Saved policy observations contain RGB and proprioception.
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--initial", type=int, default=0)
    p.add_argument("--target", required=True)
    p.add_argument("--destination", default="plate_1")
    p.add_argument("--max-steps", type=int, default=220)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--grasp-x", type=float, default=0.0)
    p.add_argument("--grasp-y", type=float, default=0.0)
    p.add_argument("--grasp-z", type=float, default=0.04)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import numpy as np
    from PIL import Image
    from libero.libero import get_libero_path
    from libero.libero.benchmark import get_benchmark_dict
    from libero.libero.envs import OffScreenRenderEnv

    suite = get_benchmark_dict()["libero_spatial"]()
    task = suite.get_task(args.task)
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=128,
                             camera_widths=128, camera_names=["agentview"])
    start = time.perf_counter()
    images, states, actions, phases = [], [], [], []
    trace = []
    try:
        env.seed(0)
        env.reset()
        obs = env.set_init_state(suite.get_task_init_states(args.task)[args.initial])
        def pos(name):
            return np.asarray(obs[name + "_pos"], dtype=np.float64).copy()
        def state():
            return np.concatenate([obs["robot0_eef_pos"], obs["robot0_eef_quat"],
                                   obs["robot0_gripper_qpos"]]).astype("float32")
        target = pos(args.target)
        destination = pos(args.destination)
        initial_eef = np.asarray(obs["robot0_eef_pos"]).copy()
        phase, phase_age = "settle", 0
        stages = []
        for step in range(args.max_steps):
            eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
            if phase == "settle":
                goal, grip = initial_eef, -1
                if phase_age >= 10:
                    target, destination = pos(args.target), pos(args.destination)
                    phase, phase_age = "approach", 0
            elif phase == "approach":
                goal, grip = target + [0, 0, 0.12], -1
                if np.linalg.norm(eef - goal) < 0.012:
                    phase, phase_age = "descend", 0
            elif phase == "descend":
                goal, grip = target + [args.grasp_x, args.grasp_y, args.grasp_z], -1
                if np.linalg.norm(eef - goal) < 0.015 or phase_age >= 40:
                    phase, phase_age = "grasp", 0
            elif phase == "grasp":
                goal, grip = target + [args.grasp_x, args.grasp_y, args.grasp_z], 1
                if phase_age >= 12:
                    phase, phase_age = "lift", 0
            elif phase == "lift":
                goal, grip = target + [args.grasp_x, args.grasp_y, 0.16], 1
                if np.linalg.norm(eef - goal) < 0.015:
                    phase, phase_age = "transfer", 0
            elif phase == "transfer":
                goal, grip = destination + [0, 0, 0.16], 1
                if np.linalg.norm(eef - goal) < 0.015:
                    phase, phase_age = "place", 0
            elif phase == "place":
                goal, grip = destination + [0, 0, 0.045], 1
                if np.linalg.norm(eef - goal) < 0.01:
                    phase, phase_age = "release", 0
            else:
                goal, grip = destination + [0, 0, 0.045], -1
            if not stages or stages[-1]["phase"] != phase:
                stages.append({"step": step, "phase": phase, "eef": eef.tolist(),
                               "target": pos(args.target).tolist()})
            delta = np.clip((goal - eef) / 0.05, -1, 1)
            action = np.asarray([*delta, 0, 0, 0, grip], dtype="float32")
            if args.collect:
                image = Image.fromarray(np.asarray(obs["agentview_image"])[::-1, ::-1])
                images.append(np.asarray(image.resize((64, 64), Image.Resampling.BILINEAR)))
                states.append(state())
                actions.append(action)
                phases.append(phase)
            if step % 5 == 0:
                trace.append({"step": step, "phase": phase, "eef": eef.tolist(),
                              "object": pos(args.target).tolist(),
                              "distance_xy": float(np.linalg.norm((pos(args.target) - destination)[:2]))})
            obs, reward, done, info = env.step(action)
            phase_age += 1
            if phase == "release" and phase_age >= 20:
                break
        final = pos(args.target)
        xy = float(np.linalg.norm((final - destination)[:2]))
        dz = float(final[2] - destination[2])
        report = {"suite": "libero_spatial", "task": args.task, "initial": args.initial,
                  "target": args.target, "destination": args.destination, "grasp_offset": [args.grasp_x, args.grasp_y, args.grasp_z],
                  "expert": "privileged simulator object poses and scripted Cartesian servo",
                  "success": bool(xy < 0.06 and -0.01 < dz < 0.10 and phase == "release"),
                  "final_xy_error": xy, "final_height_difference": dz, "steps": step + 1,
                  "phase": phase, "stages": stages, "seconds": time.perf_counter() - start,
                  "trace": trace}
        (args.output / "report.json").write_text(json.dumps(report, indent=2))
        if args.collect:
            np.savez_compressed(args.output / "demonstration.npz", images=np.stack(images),
                                states=np.stack(states), actions=np.stack(actions),
                                phases=np.asarray(phases))
    finally:
        env.close()


if __name__ == "__main__":
    main()
