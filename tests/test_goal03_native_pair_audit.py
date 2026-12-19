import copy
import unittest

from acaa_goal03.native_pair_audit import (
    audit_native, compare_episode, difference, index_native, processor_ok,
    MODEL_REVISION, OFT_COMMIT, TRANSFORMERS_COMMIT, LIBERO_COMMIT,
)


def episode(arm="B0", task=0, state=0):
    action = [0.0] * 7
    return {"type": "episode", "arm": arm, "suite": "libero_spatial",
            "task_id": task, "state_id": state, "text": "pick the bowl",
            "initial_state_sha256": "a" * 64, "status": "completed", "success": False,
            "first_observation_sha256": "b" * 64, "first_block": [action[:] for _ in range(8)],
            "trace": [{"action": action[:], "eef_position": [0.0, 0.0, 0.0], "done": False}
                      for _ in range(18)],
            "processor_calls": [{"actual_tokens": 7, "untruncated_text_tokens": 7,
                                 "matches_untruncated_text": True} for _ in range(2)]}


def session(arm):
    return {"type": "session", "arm": arm, "suite": "libero_spatial",
            "model_revision": MODEL_REVISION, "source": OFT_COMMIT,
            "transformers_source": TRANSFORMERS_COMMIT, "libero_source": LIBERO_COMMIT,
            "unnorm_key": "libero_spatial_no_noops"}


def rows(arm):
    return [session(arm)] + [episode(arm, t, s) for t in range(10) for s in (0, 1)]


class NativePairAuditTests(unittest.TestCase):
    def test_complete_pair(self):
        result = audit_native(rows("B0"), rows("B1"))
        self.assertTrue(result["passed"])
        self.assertEqual(result["parity_pairs"], 20)
        self.assertEqual(result["comparable_pairs"], 20)

    def test_missing_duplicate_and_wrong_session(self):
        for change in ("missing", "duplicate", "revision", "unnorm"):
            with self.subTest(change=change):
                a, b = rows("B0"), rows("B1")
                if change == "missing":
                    b.pop()
                elif change == "duplicate":
                    b.append(copy.deepcopy(b[-1]))
                elif change == "revision":
                    b[0]["model_revision"] = "other"
                else:
                    b[0]["unnorm_key"] = "other"
                result = audit_native(a, b)
                self.assertFalse(result["passed"])
                self.assertTrue(result["coverage_errors"])
                self.assertEqual(result["comparable_pairs"], 0)
                self.assertEqual(result["pairs"], [])

    def test_state_and_observation_mismatch_are_not_policy_evidence(self):
        for field, value, reason in (
            ("initial_state_sha256", "c" * 64, "state_or_instruction_mismatch"),
            ("text", "different task", "state_or_instruction_mismatch"),
            ("first_observation_sha256", "c" * 64, "initial_observation_mismatch"),
        ):
            with self.subTest(field=field):
                a, b = rows("B0"), rows("B1")
                b[1][field] = value
                result = audit_native(a, b)
                self.assertFalse(result["pairs"][0]["comparable"])
                self.assertEqual(result["pairs"][0]["reason"], reason)

    def test_numeric_tolerance_and_first_divergence(self):
        a, b = episode(), episode("B1")
        b["first_block"][2][3] = 0.5e-6
        self.assertTrue(compare_episode(a, b)["parity"])
        b["first_block"][2][3] = 2e-6
        b["trace"][12]["action"][4] = 0.1
        result = compare_episode(a, b)
        self.assertTrue(result["comparable"])
        self.assertFalse(result["parity"])
        self.assertEqual(result["first_block_difference"], [2, 3])
        self.assertEqual(result["first_trace_difference"], {"step": 12, "field": "action", "index": [4]})

    def test_trace_length_and_missing_position(self):
        a, b = episode(), episode("B1")
        b["trace"].pop()
        self.assertEqual(compare_episode(a, b)["first_trace_difference"]["field"], "length")
        b = episode("B1")
        b["trace"][11]["eef_position"] = None
        self.assertEqual(compare_episode(a, b)["first_trace_difference"]["field"], "eef_position")

    def test_invalid_values_and_shape_fail_closed(self):
        for mutation in ("nan", "short_action", "empty_block", "error", "bad_hash"):
            with self.subTest(mutation=mutation):
                a, b = episode(), episode("B1")
                if mutation == "nan":
                    b["trace"][11]["action"][0] = float("nan")
                elif mutation == "short_action":
                    b["first_block"][0].pop()
                elif mutation == "empty_block":
                    b["first_block"] = []
                elif mutation == "error":
                    b["status"] = "error"
                else:
                    b["first_observation_sha256"] = ""
                result = compare_episode(a, b)
                self.assertFalse(result["comparable"])
                self.assertFalse(result["parity"])

    def test_processor_audit_checks_both_views_and_truncation(self):
        a = episode()
        self.assertTrue(processor_ok(a))
        a["processor_calls"].pop()
        self.assertFalse(processor_ok(a))
        a = episode()
        a["processor_calls"][1]["matches_untruncated_text"] = False
        self.assertFalse(processor_ok(a))
        b = rows("B1")
        b[1]["processor_calls"] = []
        self.assertEqual(audit_native(rows("B0"), b)["pairs"][0]["reason"], "processor_audit_failed")

    def test_boolean_and_numeric_shape_differences(self):
        self.assertEqual(difference([1, 2], [1]), [1])
        self.assertEqual(difference(None, [0]), [])
        self.assertIsNone(difference([0.0], [1e-7]))

    def test_duplicate_session_is_rejected(self):
        a = rows("B0")
        a.append(session("B0"))
        _, _, errors = index_native(a, "B0", "libero_spatial", {(t, s) for t in range(10) for s in (0, 1)})
        self.assertIn("invalid_session_count_or_order", errors)


if __name__ == "__main__":
    unittest.main()
