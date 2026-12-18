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


def require_valid_initial(core):
    result = audit_initial(core)
    failed = [r for r in result if not r["value"] or "error" in r]
    if failed:
        raise ValueError("Invalid native initial predicates: " + repr(failed))
    return result
