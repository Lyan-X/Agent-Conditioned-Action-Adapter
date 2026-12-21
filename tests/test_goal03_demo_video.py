import unittest
from acaa_goal03.demo_video import policy_text

class DemoVideoTest(unittest.TestCase):
    def test_supported_format(self):
        self.assertEqual(policy_text("Open the middle drawer of the wooden cabinet."),
                         "open the middle drawer of the wooden cabinet")

    def test_unsupported_text_unchanged(self):
        text="Do not open the top drawer."
        self.assertEqual(policy_text(text),text)
