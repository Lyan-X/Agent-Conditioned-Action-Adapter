"""Audit native BDDL initial predicates without silently dropping failures."""


def audit_initial(core):
    initial = core.parsed_problem.get("initial_state")
    if not isinstance(initial, list) or not initial:
        raise ValueError("Missing native initial predicates")
    results = []
    for predicate in initial:
        if not isinstance(predicate, (list, tuple)) or len(predicate) not in (2, 3):
            results.append({"predicate": predicate, "value": False, "error": "Unsupported predicate shape"})
            continue
        predicate = list(predicate)
        try:
            value = bool(core._eval_predicate(predicate))
            results.append({"predicate": predicate, "value": value})
        except Exception as exc:
            results.append({"predicate": predicate, "value": False, "error": type(exc).__name__})
    return results


def require_target_initial(core, goal_predicates):
    """Require the two target objects' declared relations after stabilization."""
    targets = [p[1] for p in goal_predicates]
    if len(targets) != 2 or len(set(targets)) != 2:
        raise ValueError("Two distinct target objects are required")
    result = audit_initial(core)
    for target in targets:
        matches = [r for r in result if isinstance(r["predicate"], list)
                   and len(r["predicate"]) >= 2 and r["predicate"][1] == target]
        if len(matches) != 1 or not matches[0]["value"] or "error" in matches[0]:
            raise ValueError("Invalid native initial target relation: " + repr(target))
    return result
