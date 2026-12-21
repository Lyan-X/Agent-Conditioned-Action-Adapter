import unittest
from acaa_goal03.canonical_context import add_preferred_grammar, canonical_prompt
from acaa_goal03 import fast_rua
from acaa_goal03.libero_cases import make_case


class CanonicalPromptTests(unittest.TestCase):
    def test_only_system_prompt_changes(self):
        case = make_case(3, 0, "C3", 0)
        base = fast_rua.initial_messages(case, None, True, True, True)
        changed = add_preferred_grammar(base)
        self.assertEqual(changed[1:], base[1:])
        self.assertIn("additional sentences", changed[0]["content"][0]["text"])
        self.assertNotIn("preferred", base[0]["content"][0]["text"])

    def test_guard_and_restore(self):
        original = fast_rua.initial_messages
        case = make_case(3, 0, "C1", 0)
        with canonical_prompt():
            with self.assertRaises(ValueError):
                fast_rua.initial_messages(case, None, False, True, True)
            self.assertIn("template", fast_rua.initial_messages(case, None, True, True, True)[0]["content"][0]["text"])
        self.assertIs(fast_rua.initial_messages, original)
