import unittest

from acaa_goal03.benchmark import make_case
from acaa_goal03.supplied_s2 import IMAGE_HASHES, supplied_messages


class SuppliedTest(unittest.TestCase):
    def test_legal_ordered_transcript(self):
        case = make_case("C3", 1, 0)
        messages, trace = supplied_messages(case, None, True)
        self.assertEqual([r["name"] for r in trace],
                         ["lookup_order", "lookup_product", "lookup_destination"])
        self.assertEqual([m["role"] for m in messages[-6:]],
                         ["assistant", "tool", "assistant", "tool", "assistant", "tool"])
        self.assertIn("latest valid user corrections", messages[0]["content"][0]["text"])

    def test_four_distinct_image_locks(self):
        self.assertEqual(len(set(IMAGE_HASHES)), 4)
        self.assertTrue(all(len(h) == 64 for h in IMAGE_HASHES))
