import unittest
from acaa_goal03.drawer_agent_evidence import semantic, sanitize


class DrawerEvidenceTests(unittest.TestCase):
    def test_semantic_checks_the_requested_drawer(self):
        self.assertEqual(semantic("Open the middle drawer of the cabinet.", 0), "complete")
        self.assertEqual(semantic("Open the top drawer of the cabinet.", 0), "wrong_target")
        self.assertEqual(semantic("", 0), "no_text")

    def test_rejects_unknown_trace_fields(self):
        with self.assertRaises(ValueError):
            sanitize({"type": "drawer_agent_episode", "trace": [{"private": 1}]})
