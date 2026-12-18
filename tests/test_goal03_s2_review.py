import unittest
from acaa_goal03.s2_review import review


class ReviewTests(unittest.TestCase):
    def test_strict_and_ambiguous(self):
        self.assertEqual(review({"status":"completed", "variant":0,
            "final_text":"Move the black bowl closer to the plate onto the plate."})["category"], "strict_complete")
        self.assertEqual(review({"status":"completed", "variant":0,
            "final_text":"Move the black bowl closer to the plate."})["category"], "ambiguous")
        self.assertEqual(review({"status":"completed", "variant":0,
            "final_text":"Move the black bowl farther from the plate onto the plate."})["category"], "wrong_target")
        self.assertEqual(review({"status":"turn_limit", "variant":0, "final_text":""})["category"], "no_output")

    def test_unknown_requires_review(self):
        with self.assertRaises(ValueError):
            review({"status":"completed", "variant":0, "final_text":"Unreviewed output"})


if __name__ == "__main__":
    unittest.main()
