import unittest
from acaa_goal03.telemetry import summarize_events
from acaa_goal03.openvla_bridge import TokenAuditProcessor


class FakeProcessor:
    def __init__(self):
        self.tokenizer = lambda *a, **kw: {"input_ids": [1, 2, 3]}

    def __call__(self, prompt, image):
        return {"input_ids": [[1, 2]]}


class TelemetryTests(unittest.TestCase):
    def test_events_exclude_warmup_and_detect_lift(self):
        first = {"eef_distance": .01, "gripper_contact": True, "grasp_proxy": True,
                 "height_change": .04, "on_destination": False}
        last = dict(first, on_destination=True)
        trace = [{"objects": {"a": first}}, {"objects": {"b": first}},
                 {"objects": {"b": last}}, {"telemetry_error": "failed"}]
        result = summarize_events(trace, 1, ["a", "b"])
        self.assertEqual(result["first_lift"], {"step": 0, "object": "b"})
        self.assertEqual(result["first_placement"], {"step": 1, "object": "b"})
        self.assertEqual(result["telemetry_errors"], 1)

    def test_processor_preserves_output_and_flags_mismatch(self):
        proxy = TokenAuditProcessor(FakeProcessor())
        self.assertEqual(proxy("test", None), {"input_ids": [[1, 2]]})
        self.assertEqual(proxy.take(), [{"actual_tokens": 2, "untruncated_text_tokens": 3,
                                         "matches_untruncated_text": False}])
        self.assertEqual(proxy.take(), [])


if __name__ == "__main__":
    unittest.main()
