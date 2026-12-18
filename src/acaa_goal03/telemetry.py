"""Read-only simulator telemetry for context episodes. Never passed to the policy."""
import math
from acaa_goal03.openvla_bridge import TraceEnv


class ContextTraceEnv(TraceEnv):
    def __init__(self, env, objects, destination):
        super().__init__(env)
        self.objects = tuple(objects)
        self.destination = destination
        self.initial_positions = {}

    def positions(self):
        core = self.env.env
        return {name: [float(x) for x in core.object_states_dict[name].get_geom_state()["pos"]]
                for name in self.objects}

    def set_init_state(self, state):
        obs = self.env.set_init_state(state)
        self.initial_positions = self.positions()
        return obs

    def step(self, action):
        result = super().step(action)
        obs = result[0]
        try:
            core = self.env.env
            gripper = core.robots[0].gripper
            eef = [float(x) for x in obs["robot0_eef_pos"]]
            positions = self.positions()
            details = {}
            for name in self.objects:
                obj = core.get_object(name)
                details[name] = {
                    "position": positions[name],
                    "height_change": positions[name][2] - self.initial_positions[name][2],
                    "eef_distance": math.dist(eef, positions[name]),
                    "gripper_contact": bool(core.check_contact(gripper, obj)),
                    "grasp_proxy": bool(core._check_grasp(gripper, obj)),
                    "on_destination": bool(core._eval_predicate(["on", name, self.destination])),
                }
            self.trace[-1]["objects"] = details
        except (AttributeError, KeyError, TypeError, NotImplementedError) as exc:
            self.trace[-1]["telemetry_error"] = repr(exc)
        return result


def summarize_events(trace, wait_steps, objects):
    """Report first observed events. Lift and approach are operational proxies."""
    events = {"first_approach": None, "first_contact": None, "first_grasp": None,
              "first_lift": None, "first_placement": None, "telemetry_errors": 0}
    for index, row in enumerate(trace[wait_steps:]):
        if "telemetry_error" in row:
            events["telemetry_errors"] += 1
        for name in objects:
            d = row.get("objects", {}).get(name)
            if d is None:
                continue
            matches = {
                "first_approach": d["eef_distance"] <= 0.05,
                "first_contact": d["gripper_contact"],
                "first_grasp": d["grasp_proxy"],
                "first_lift": d["height_change"] >= 0.03 and d["grasp_proxy"],
                "first_placement": d["on_destination"],
            }
            for key, match in matches.items():
                if match and events[key] is None:
                    events[key] = {"step": index, "object": name}
    return events
