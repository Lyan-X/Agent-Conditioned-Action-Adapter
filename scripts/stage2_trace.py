"""Evaluator-only per-step traces for diagnosing frozen policy failures."""
import numpy as np
import torch

from stage2_spatial import project_pixels


def first_action_and_goal(policy, image, state, context, mask):
    raw = policy.predict(image, state, context, mask)[0, 0]
    goal = raw[:3] * policy.goal_scale + policy.goal_center
    delta = ((goal - state[0, :3]) / 0.05).clamp(-1, 1)
    action = torch.cat((delta, torch.zeros_like(delta), torch.tanh(raw[3:4] / 2)))
    return action.clamp(-1, 1).cpu().numpy(), goal.cpu().numpy()


class FailureTrace:
    def __init__(self, initial, descriptor, family, target_name, observation, expert_action):
        positions = observation["evaluation_positions"]
        target = np.asarray(positions[target_name])
        camera = np.asarray(observation["evaluation_camera"])
        self.data = {"initial": initial, "descriptor": descriptor, "family": family,
            "target_name": target_name, "initial_target_world": target.tolist(),
            "initial_target_pixel_xy": project_pixels(target[None], camera)[0].tolist(),
            "initial_plate_world": observation["evaluation_plate"],
            "expert_first_action": expert_action.tolist(), "events": {}, "steps": []}
        self.target = target_name

    def update(self, step, state_before, raw_action, action, goal, observation, state, detector):
        position = np.asarray(observation["evaluation_positions"][self.target])
        plate = np.asarray(observation["evaluation_plate"])
        approach = np.linalg.norm(state[:3] - position - [0, 0.04, 0.025]) < 0.055
        events = self.data["events"]
        for label, condition in (("approach", approach), ("close", action[6] > 0),
                ("first_lift", detector.first_step is not None),
                ("target_lift", self.target in detector.lifted)):
            if condition and label not in events:
                events[label] = step
        self.data["steps"].append({"step": step, "state_before": state_before.tolist(),
            "predicted_waypoint": goal.tolist(), "raw_action": raw_action.tolist(),
            "executed_action": action.tolist(), "state_after": state.tolist(),
            "object_positions": observation["evaluation_positions"], "plate": plate.tolist(),
            "success_predicate": observation["outcome"]["success"]})

    def finish(self, success, lift, approached, transported, released):
        if success:
            category = "success"
        elif lift["first_lift_correct"] is False and not lift["target_lifted"]:
            category = "wrong_first_lift"
        elif not approached:
            category = "no_target_approach"
        elif not lift["target_lifted"]:
            category = "approach_without_target_lift"
        elif not transported:
            category = "lift_without_transport"
        elif not released:
            category = "transport_without_release"
        else:
            category = "unstable_placement"
        self.data["observed_failure_category"] = category
        self.data["success"] = success
        self.data["lift"] = lift
        return self.data
