"""Small LIBERO adapter for reproducible paired manipulation experiments.

Object poses are exposed only to the scripted expert and evaluator.
"""
from pathlib import Path
import os
import numpy as np
from PIL import Image


class LiberoScene:
    def __init__(self, task_id=0):
        os.environ.setdefault("MUJOCO_GL", "egl")
        from libero.libero import get_libero_path
        from libero.libero.benchmark import get_benchmark_dict
        from libero.libero.envs import OffScreenRenderEnv
        self.suite = get_benchmark_dict()["libero_spatial"]()
        self.task_id = task_id
        task = self.suite.get_task(task_id)
        bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        self.env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=128,
                                      camera_widths=128, camera_names=["agentview"])
        self.obs = None

    def reset(self, initial_id):
        self.env.seed(0)
        self.env.reset()
        self.obs = self.env.set_init_state(self.suite.get_task_init_states(self.task_id)[initial_id])
        for _ in range(10):
            self.step(np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32))
        return self.observation()

    def observation(self):
        image = Image.fromarray(np.asarray(self.obs["agentview_image"])[::-1, ::-1]).convert("RGB")
        image = np.asarray(image.resize((64, 64), Image.Resampling.BILINEAR)).copy()
        state = np.concatenate([self.obs["robot0_eef_pos"], self.obs["robot0_eef_quat"],
                                self.obs["robot0_gripper_qpos"]]).astype(np.float32)
        return image, state

    def image(self):
        return Image.fromarray(np.asarray(self.obs["agentview_image"])[::-1, ::-1]).convert("RGB")

    def position(self, name):
        return np.asarray(self.obs[name + "_pos"], dtype=np.float64).copy()

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (7,) or not np.isfinite(action).all() or np.abs(action).max() > 1.00001:
            raise ValueError("Expected a finite normalized seven-dimensional action")
        self.obs, _, _, _ = self.env.step(action)

    def evaluate(self, target, destination="plate_1"):
        delta = self.position(target) - self.position(destination)
        return {"xy_error": float(np.linalg.norm(delta[:2])),
                "height_difference": float(delta[2]),
                "success": bool(np.linalg.norm(delta[:2]) < 0.06 and -0.01 < delta[2] < 0.10)}

    def close(self):
        self.env.close()


def candidates(scene):
    names = ["akita_black_bowl_1", "akita_black_bowl_2"]
    names.sort(key=lambda n: np.linalg.norm((scene.position(n) - scene.position("plate_1"))[:2]))
    return {"closer to the plate": names[0], "farther from the plate": names[1]}


def expert_rollout(scene, target, max_steps=180):
    target_pos = scene.position(target)
    destination = scene.position("plate_1")
    offset = np.array([0.0, 0.04, 0.0])
    phase, age = "approach", 0
    images, states, actions, phases = [], [], [], []
    for step in range(max_steps):
        eef = np.asarray(scene.obs["robot0_eef_pos"], dtype=np.float64)
        if phase == "approach":
            goal, grip = target_pos + offset + [0, 0, 0.12], -1
            if np.linalg.norm(eef - goal) < 0.012:
                phase, age = "descend", 0
        elif phase == "descend":
            goal, grip = target_pos + offset + [0, 0, 0.025], -1
            if np.linalg.norm(eef - goal) < 0.015 or age >= 40:
                phase, age = "grasp", 0
        elif phase == "grasp":
            goal, grip = target_pos + offset + [0, 0, 0.025], 1
            if age >= 12:
                phase, age = "lift", 0
        elif phase == "lift":
            goal, grip = target_pos + offset + [0, 0, 0.16], 1
            if np.linalg.norm(eef - goal) < 0.015:
                phase, age = "transfer", 0
        elif phase == "transfer":
            goal, grip = destination + offset + [0, 0, 0.16], 1
            if np.linalg.norm(eef - goal) < 0.015:
                phase, age = "place", 0
        elif phase == "place":
            goal, grip = destination + offset + [0, 0, 0.045], 1
            if np.linalg.norm(eef - goal) < 0.01 or age >= 40:
                phase, age = "release", 0
        else:
            goal, grip = destination + offset + [0, 0, 0.045], -1
        action = np.asarray([*np.clip((goal - eef) / 0.05, -1, 1), 0, 0, 0, grip], dtype=np.float32)
        image, state = scene.observation()
        images.append(image)
        states.append(state)
        actions.append(action)
        phases.append(phase)
        scene.step(action)
        age += 1
        if phase == "release" and age >= 20:
            break
    outcome = scene.evaluate(target)
    outcome.update(phase=phase, steps=step + 1, success=outcome["success"] and phase == "release")
    return {"images": np.stack(images), "states": np.stack(states), "actions": np.stack(actions),
            "phases": np.asarray(phases)}, outcome

