"""Evaluation-only lift proxy. Object poses never enter the policy."""
import numpy as np


class LiftDetector:
    def __init__(self, initial_positions, target):
        self.initial_z = {name: float(pos[2]) for name, pos in initial_positions.items()}
        self.target = target
        self.streak = {name: 0 for name in initial_positions}
        self.lifted = set()
        self.first = None
        self.first_step = None

    def update(self, positions, eef, gripper, step):
        newly_lifted = []
        for name, pos in positions.items():
            pos = np.asarray(pos)
            rise = float(pos[2] - self.initial_z[name])
            held = gripper > 0 and rise >= 0.04 and np.linalg.norm(pos - eef[:3]) <= 0.11
            self.streak[name] = self.streak[name] + 1 if held else 0
            if self.streak[name] >= 3 and name not in self.lifted:
                self.lifted.add(name)
                newly_lifted.append((rise, name))
        if self.first is None and newly_lifted:
            self.first = max(newly_lifted)[1]
            self.first_step = step

    def result(self, success):
        first_correct = self.first == self.target if self.first is not None else None
        target_lifted = self.target in self.lifted
        failure = None
        if not success:
            failure = ("no_detected_lift" if self.first is None else
                       "wrong_first_lift" if not target_lifted else "placement_failure")
        return {"target_lifted": target_lifted, "first_lift_correct": first_correct,
                "first_lift_step": self.first_step, "failure_type": failure}
