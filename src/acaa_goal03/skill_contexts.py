"""Symbolic context fixtures for the three privileged skill candidates.

These fixtures have no captured image or learned-policy score. Region language
is provisional until visual grounding is audited in the simulator.
"""
from dataclasses import dataclass
import random

from acaa_goal03.benchmark import Case


@dataclass(frozen=True)
class SkillSpec:
    action: str
    target: str
    destinations: tuple
    distractor: str

    def instruction(self, variant):
        dest = self.destinations[variant]
        if self.action == "open":
            return f"Open {dest} of {self.target}."
        if self.action == "push":
            return f"Push {self.target} to {dest}."
        return f"Pick up {self.target} and place it on {dest}."


SPECS = {
    "pick": SkillSpec("place", "the black bowl on the cookie box",
                      ("the plate", "the marked table region"), "the black bowl on the cabinet"),
    "drawer": SkillSpec("open", "the wooden cabinet",
                        ("the middle drawer", "the top drawer"), "the stove"),
    "push": SkillSpec("push", "the plate",
                      ("the region in front of the stove", "the alternate marked region"), "the cookie box"),
}
FAMILIES = ("C1", "C3", "C5")
FIXTURE_SEED = 3300441


def make_skill_case(skill, family, variant, seed=FIXTURE_SEED):
    if skill not in SPECS or family not in FAMILIES or variant not in (0, 1):
        raise ValueError("Unknown skill, family or variant")
    spec = SPECS[skill]
    dest = spec.destinations[variant]
    rng = random.Random(seed + list(SPECS).index(skill))
    product_id, distractor_id, dest0, dest1 = map(str, rng.sample(range(100, 999), 4))
    orders, products, destinations, history = {}, {}, {}, ()
    if family == "C1":
        instruction = "Carry out the assigned " + spec.action + " operation."
        orders = {"current": {"target": spec.target, "destination": dest}}
    elif family == "C3":
        instruction = "Carry out the current " + spec.action + " order."
        orders = {"current": {"product_id": product_id, "destination_id": (dest0, dest1)[variant]}}
        products = {product_id: {"target": spec.target}, distractor_id: {"target": spec.distractor}}
        destinations = {dest0: {"destination": spec.destinations[0]},
                        dest1: {"destination": spec.destinations[1]}}
    else:
        instruction = "Execute now."
        history = (("user", spec.instruction(1-variant)), ("assistant", "Acknowledged."),
                   ("user", "Change the destination to " + dest + ". Keep the other requirements."),
                   ("assistant", "Acknowledged."))
    return Case(family, "symbolic_" + skill, variant, instruction, history,
                orders, products, destinations, spec.target, dest)


def reference(skill, variant):
    return SPECS[skill].instruction(variant)


def structured(case):
    """Return the legal lookup trace and resolved fields for C1/C3 only."""
    trace = []
    def call(name, **args):
        result = case.dispatch(name, args)
        trace.append({"name": name, "arguments": args, "result": result})
        return result
    if case.family == "C1":
        order = call("lookup_order", order_id="current")
        return order["target"], order["destination"], trace
    if case.family == "C3":
        order = call("lookup_order", order_id="current")
        target = call("lookup_product", product_id=order["product_id"])["target"]
        dest = call("lookup_destination", destination_id=order["destination_id"])["destination"]
        return target, dest, trace
    raise ValueError("History cases have no tool trace")
