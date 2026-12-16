"""Inspect a real LIBERO scene for the counterfactual benchmark.

Run with an already configured LIBERO interpreter and LIBERO_CONFIG_PATH.
Outputs are private experiment artifacts. No model receives simulator ground truth.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--initial", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    import numpy as np
    from PIL import Image
    try:
        from libero.libero import get_libero_path
        from libero.libero.benchmark import get_benchmark_dict
        from libero.libero.envs import OffScreenRenderEnv
    except ModuleNotFoundError as exc:
        if exc.name not in {"libero.libero", "libero.libero.benchmark", "libero.libero.envs"}:
            raise
        from libero import get_libero_path
        from libero.benchmark import get_benchmark_dict
        from libero.envs import OffScreenRenderEnv

    suite = get_benchmark_dict()["libero_spatial"]()
    task = suite.get_task(args.task)
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
    try:
        env.seed(0)
        env.reset()
        obs = env.set_init_state(suite.get_task_init_states(args.task)[args.initial])
        for key in ("agentview_image", "robot0_eye_in_hand_image"):
            Image.fromarray(np.asarray(obs[key])[::-1, ::-1]).save(args.output / (key + ".png"))
        inner = env.env
        objects = {}
        for name, obj in getattr(inner, "objects_dict", {}).items():
            root = getattr(obj, "root_body", None)
            position = None if root is None else inner.sim.data.get_body_xpos(root).tolist()
            objects[name] = {"root_body": root, "position": position}
        fixtures = {}
        for name, obj in getattr(inner, "fixtures_dict", {}).items():
            root = getattr(obj, "root_body", None)
            fixtures[name] = {"root_body": root}
        result = {
            "suite": "libero_spatial", "task_id": args.task, "initial_id": args.initial,
            "instruction": task.language, "observation_shapes": {k: list(np.shape(v)) for k, v in obs.items()},
            "objects": objects, "fixtures": fixtures,
            "action_dim": inner.robots[0].action_dim,
            "controller": type(inner.robots[0].controller).__name__,
            "control_freq": inner.control_freq,
            "eef_position": np.asarray(obs["robot0_eef_pos"]).tolist(),
            "eef_quaternion": np.asarray(obs["robot0_eef_quat"]).tolist(),
            "gripper": np.asarray(obs["robot0_gripper_qpos"]).tolist(),
        }
        (args.output / "scene.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    finally:
        env.close()


if __name__ == "__main__":
    main()
