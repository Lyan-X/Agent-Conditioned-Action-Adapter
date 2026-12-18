"""Symbolic context fixtures. Layout IDs are candidates, not validated simulations."""
from dataclasses import dataclass
import json
import random
import re


@dataclass(frozen=True)
class Case:
    family: str
    layout: str
    variant: int
    instruction: str
    history: tuple
    orders: dict
    products: dict
    destinations: dict
    expected_target: str
    expected_destination: str = "the plate"

    @property
    def key(self):
        return f"{self.family}:{self.layout}:{self.variant}"

    def tools(self):
        if self.family == "C1":
            return ("lookup_order",)
        if self.family == "C3":
            return ("lookup_order", "lookup_product", "lookup_destination")
        return ()

    def dispatch(self, name, arguments):
        keys = {
            "lookup_order": ("order_id", self.orders),
            "lookup_product": ("product_id", self.products),
            "lookup_destination": ("destination_id", self.destinations),
        }
        if name not in self.tools() or name not in keys:
            raise ValueError("Unregistered tool")
        arg, table = keys[name]
        if not isinstance(arguments, dict) or set(arguments) != {arg}:
            raise ValueError("Invalid arguments")
        value = str(arguments[arg])
        if value not in table:
            raise ValueError("Unknown key")
        return table[value]


def make_case(family, layout_index, variant):
    if family not in ("C1", "C3", "C5") or variant not in (0, 1):
        raise ValueError("Invalid case")
    layout = f"candidate_{layout_index:03d}"
    targets = ("the black bowl closer to the plate", "the black bowl farther from the plate")
    target = targets[variant]
    rng = random.Random(31003 + layout_index)
    product_ids = [str(x) for x in rng.sample(range(100, 999), 2)]
    destination_id = str(rng.randrange(10, 99))
    orders, products, destinations, history = {}, {}, {}, ()
    if family == "C1":
        instruction = "Move the assigned black bowl onto the plate."
        orders = {"current": {"target": target, "destination": "the plate"}}
    elif family == "C3":
        instruction = "Carry out the current order."
        orders = {"current": {"product_id": product_ids[variant], "destination_id": destination_id}}
        products = dict(zip(product_ids, targets))
        destinations = {destination_id: {"destination": "the plate"}}
        products = {k: {"target": v} for k, v in products.items()}
    else:
        instruction = "Execute now."
        history = (
            ("user", f"Move {targets[1-variant]} onto the plate."),
            ("assistant", "Acknowledged."),
            ("user", f"Change the target to {target}. Keep the destination unchanged."),
            ("assistant", "Acknowledged."),
        )
    return Case(family, layout, variant, instruction, history, orders, products, destinations, target)


def tool_schema(name):
    arg, desc = {
        "lookup_order": ("order_id", "Look up the order record."),
        "lookup_product": ("product_id", "Look up the object description for a product ID."),
        "lookup_destination": ("destination_id", "Look up the destination description for an ID."),
    }[name]
    return {"type": "function", "function": {
        "name": name, "description": desc, "parameters": {
            "type": "object", "properties": {arg: {"type": "string"}}, "required": [arg],
            "additionalProperties": False}}}


def structured_trace(case):
    """Deterministic conditional tool baseline, with every lookup recorded."""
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
    # Structured history renderer reads the recorded update and the first instruction.
    target = re.search(r"Change the target to (.+?)\. Keep the destination", case.history[2][1]).group(1)
    dest = re.search(r" onto (.+?)\.$", case.history[0][1]).group(1)
    return target, dest, trace


def complete_text(target, destination):
    return f"Move {target} onto {destination}."


def baseline_text(case, arm):
    if arm == "U":
        return case.instruction
    if arm == "F":
        return complete_text(case.expected_target, case.expected_destination)
    if arm == "T":
        target, dest, _ = structured_trace(case)
        return complete_text(target, dest)
    if arm == "C":
        parts = [f"{role}: {text}" for role, text in case.history] + ["user: " + case.instruction]
        _, _, trace = structured_trace(case)
        parts.extend(json.dumps(row, sort_keys=True) for row in trace)
        return "\n".join(parts)
    raise ValueError("Generated arms require a real agent run")


def semantic_check(text, case):
    """Conservative lexical screen. Ambiguous language requires manual review."""
    t = text.lower()
    if re.search(r"\b(not|never|don't|do not|instead of|rather than|except)\b", t):
        return {"status": "review", "target": None, "destination": None}
    if case.expected_target not in ("the black bowl closer to the plate", "the black bowl farther from the plate"):
        return {"status": "review", "contains_expected_target": case.expected_target.lower() in t,
                "explicit_destination": bool(re.search(r"\b(onto|on|in|into)\s+(?:the\s+)?plate\b", t))}
    near = bool(re.search(r"\b(closer|closest|nearer|nearest)\b", t))
    far = bool(re.search(r"\b(farther|further|farthest|furthest)\b", t))
    if near == far:
        return {"status": "review", "target": None, "destination": None}
    target = "the black bowl closer to the plate" if near else "the black bowl farther from the plate"
    # The plate must occur as the placement destination, not only as the reference.
    destination = "the plate" if re.search(r"\b(onto|on|in|into)\s+(?:the\s+)?plate\b", t) else None
    status = "correct" if target == case.expected_target and destination == case.expected_destination else "incorrect"
    return {"status": status, "target": target, "destination": destination}
