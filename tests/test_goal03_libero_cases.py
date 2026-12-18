import unittest
from types import SimpleNamespace
from acaa_goal03.benchmark import structured_trace, baseline_text
from acaa_goal03.libero_cases import build_variants, make_case, physical_hash
from acaa_goal03.paired_sim import ExclusiveGoal, run_exclusive

BDDL = """(define (problem test)
(:language Move the bowl)
(:objects bowl_1 bowl_2 - bowl plate_1 - plate)
(:obj_of_interest bowl_1 plate_1)
(:init (On bowl_1 region_1) (On bowl_2 region_2) (On plate_1 region_3))
(:goal (And (On bowl_1 plate_1))))"""


class FakeImage:
    def tobytes(self):
        return b"same"


class FakeEnvironment:
    def __init__(self, outcome):
        self.env = self
        self.outcome = outcome
        self.n = 0
        self.seed_seen = None

    def seed(self, value):
        self.seed_seen = value

    def reset(self):
        self.n = 0

    def set_init_state(self, state):
        return {}

    def _eval_predicate(self, predicate):
        return self.n == 3 and predicate[1] in self.outcome

    def step(self, action):
        self.n += 1
        return {}, 0, False, {}


class LiberoCaseTests(unittest.TestCase):
    def test_only_goal_and_language_change(self):
        variants = build_variants(BDDL, ("the first bowl", "the second bowl"))
        self.assertEqual(physical_hash(variants[0]["bddl"]), physical_hash(variants[1]["bddl"]))
        self.assertEqual(variants[1]["predicate"], ["on", "bowl_2", "plate_1"])
        with self.assertRaises(ValueError):
            build_variants(BDDL.replace("bowl_2 region_2", "missing region_2"),
                           ("first", "second"))

    def test_symbolic_case_contract(self):
        for f in ("C1", "C3", "C5"):
            for v in (0, 1):
                c = make_case(3, 4, f, v)
                target, dest, _ = structured_trace(c)
                self.assertEqual((target, dest), (c.expected_target, "the plate"))
                self.assertIn(target, baseline_text(c, "T"))

    def test_exclusive_monitor(self):
        self.assertEqual(ExclusiveGoal(["on","a","p"], ["on","b","p"], lambda _: True).check(),
                         "both_goals")

    def test_context_stops_on_wrong_goal(self):
        cfg = SimpleNamespace(num_steps_wait=1, model_family="openvla", num_open_loop_steps=2)
        prepare = lambda obs: ({k: FakeImage() for k in ("full_image", "wrist_image", "state")}, None)
        infer = lambda obs, text: [[0]*7, [0]*7]
        for outcome, expected in (({"a"}, None), ({"b"}, "wrong_goal"), ({"a","b"}, "both_goals")):
            env = FakeEnvironment(outcome)
            result = run_exclusive(cfg, env, None, "text", ["on","a","p"], ["on","b","p"],
                                   prepare, infer, lambda a,_: a, lambda _: [0]*7, 5)
            self.assertEqual(result["failure"], expected)
            self.assertEqual(result["success"], expected is None)
            self.assertEqual(env.seed_seen, 0)

    def test_no_generated_text_is_end_to_end_failure(self):
        result = run_exclusive(None, None, None, "", [], [], None, None, None, None, 5)
        self.assertEqual(result["failure"], "upstream_no_text")


if __name__ == "__main__":
    unittest.main()
