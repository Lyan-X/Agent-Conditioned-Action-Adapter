"""Learned waypoint-conditioned continuous controller.

Waypoints are supervised from the scripted expert's actions and proprioception.
No simulator object pose is supplied to the policy at inference.
"""
import numpy as np
import torch
from acaa.adapter import ActionAdapter
from policy_runtime import Policy


def recover_goals(states, actions, phases):
    """Recover constant expert servo goals from unsaturated action coordinates."""
    phase_for_action = phases.copy()
    for t in range(1, len(phases)):
        if phases[t] != phases[t - 1]:
            phase_for_action[t] = phases[t - 1]
    goals = np.zeros((len(actions), 3), dtype=np.float32)
    for phase in np.unique(phase_for_action):
        indices = np.flatnonzero(phase_for_action == phase)
        for axis in range(3):
            eligible = indices[np.abs(actions[indices, axis]) < 0.999]
            if not len(eligible):
                raise ValueError("Cannot recover an unsaturated expert goal")
            values = states[eligible, axis] + 0.05 * actions[eligible, axis]
            goals[indices, axis] = np.median(values)
    predicted = np.clip((goals - states[:, :3]) / 0.05, -1, 1)
    error = np.abs(predicted - actions[:, :3])
    if float(error.mean()) > 0.01:
        raise ValueError("Recovered goals do not reproduce expert controls")
    return goals


class WaypointPolicy(Policy):
    def __init__(self, arm, vocab_size=0, width=128, hidden_size=2560):
        super().__init__(arm, vocab_size, width, hidden_size)
        self.core = ActionAdapter(hidden_size=hidden_size if arm in ("latent", "latent_last") else width,
            vision_size=width, state_size=11, width=width, heads=4, decoder_layers=2,
            max_context_layers=4, horizon=8, action_dim=4)
        self.register_buffer("goal_center", torch.tensor([0.0, 0.15, 1.0]))
        self.register_buffer("goal_scale", torch.tensor([0.2, 0.2, 0.15]))

    def predict(self, image, state, context=None, mask=None):
        vision = self.vision(image)
        state = (state - self.state_mean) / self.state_std.clamp_min(0.02)
        if self.arm in ("text", "subgoal", "generated", "structured"):
            context = self.context_embedding(context.long())
        elif self.arm in ("latent", "latent_last"):
            context = context.float()
        return self.core(context, vision, state, agent_padding_mask=mask)

    def forward(self, image, state, context=None, mask=None):
        raw = self.predict(image, state, context, mask)
        goals = raw[..., :3] * self.goal_scale + self.goal_center
        grip = torch.tanh(raw[..., 3:4] / 2)
        pos = state[:, :3]
        actions = []
        for h in range(raw.shape[1]):
            delta = ((goals[:, h] - pos) / 0.05).clamp(-1, 1)
            actions.append(torch.cat((delta, torch.zeros_like(delta), grip[:, h]), dim=-1))
            pos = pos + 0.05 * delta
        return torch.stack(actions, dim=1)


class ReleaseGuard:
    """Common proprioceptive release controller for single-step waypoint replanning.

    It releases after a sustained grasp, horizontal transport, descent and a
    small predicted position error. It uses no simulator object information.
    """
    def __init__(self):
        self.start = None
        self.peak_z = None
        self.closed_steps = 0
        self.near_steps = 0
        self.released = False

    def apply(self, action, state):
        action = action.copy()
        if self.released:
            action[6] = -1
            return action
        if action[6] <= 0:
            self.start = None
            self.peak_z = None
            self.closed_steps = 0
            self.near_steps = 0
            return action
        pos = np.asarray(state[:3])
        if self.start is None:
            self.start = pos.copy()
            self.peak_z = float(pos[2])
        self.peak_z = max(self.peak_z, float(pos[2]))
        self.closed_steps += 1
        transported = np.linalg.norm(pos[:2] - self.start[:2]) >= 0.06
        descended = self.peak_z - float(pos[2]) >= 0.045
        near_goal = np.linalg.norm(action[:3] * 0.05) <= 0.025
        self.near_steps = self.near_steps + 1 if transported and descended and near_goal else 0
        if self.closed_steps >= 12 and self.near_steps >= 3:
            self.released = True
            action[6] = -1
        return action
