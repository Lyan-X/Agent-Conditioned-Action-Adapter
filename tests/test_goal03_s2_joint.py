import unittest
from acaa_goal03.skill_s2_joint import analyze


def fixture():
    rows = []
    for i in range(24):
        for arm in ("G", "G+"):
            for group in ("id", "format"):
                strict = group == "format" or i < (16 if arm == "G" else 8)
                complete = i < (16 if group == "format" else (20 if arm == "G" else 22))
                rows.append({"group": group, "key": [i, "pick", 0, arm],
                    "raw_trace_equal": True, "parse_errors": 0, "xml_extra": 0,
                    "link_reason": "linked" if strict else "tool_error", "label": "P" if complete else "F"})
    return rows


class JointTests(unittest.TestCase):
    def test_counts(self):
        r = analyze({"records": fixture()})
        self.assertEqual(r["all"]["strict"]["before"], 24)
        self.assertEqual(r["all"]["complete"]["after"], 32)
        self.assertEqual(r["all"]["joint"]["before"], 24)

    def test_duplicates_and_missing(self):
        rows = fixture()
        with self.assertRaises(ValueError):
            analyze({"records": rows + [rows[0]]})
        with self.assertRaises(ValueError):
            analyze({"records": rows[:-1]})

    def test_raw_mismatch(self):
        rows = fixture()
        rows[0]["raw_trace_equal"] = False
        with self.assertRaises(ValueError):
            analyze({"records": rows})
