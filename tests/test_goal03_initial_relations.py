import unittest
from types import SimpleNamespace
from acaa_goal03.initial_relations import audit_initial, require_target_initial


class InitialRelationsTest(unittest.TestCase):
    def test_false_and_unknown_are_preserved(self):
        def evaluate(p):
            if p[1] == "unknown":
                raise KeyError()
            return p[1] == "valid"
        core = SimpleNamespace(parsed_problem={"initial_state": [
            ["on", "valid", "region"], ["on", "false", "region"], ["on", "unknown", "region"]]},
            _eval_predicate=evaluate)
        results = audit_initial(core)
        self.assertEqual([r["value"] for r in results], [True, False, False])
        self.assertEqual(results[-1]["error"], "KeyError")
        with self.assertRaises(ValueError):
            require_target_initial(core, [["on", "valid", "plate"], ["on", "false", "plate"]])

    def test_missing_initial_state_fails(self):
        with self.assertRaises(ValueError):
            audit_initial(SimpleNamespace(parsed_problem={}))

    def test_unrelated_false_predicates_are_reported_not_gated(self):
        core = SimpleNamespace(parsed_problem={"initial_state": [
            ["on", "a", "support"], ["on", "b", "support"], ["on", "plate", "region"]]},
            _eval_predicate=lambda p: p[1] != "plate")
        audit = require_target_initial(core, [["on", "a", "plate"], ["on", "b", "plate"]])
        self.assertFalse(audit[-1]["value"])
