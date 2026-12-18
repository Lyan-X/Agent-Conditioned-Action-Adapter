import unittest
from acaa_goal03.statistics import summarize, quantile
from acaa_goal03.s2_audit import analyze


class StatisticsTests(unittest.TestCase):
    def test_paired_and_missing(self):
        plan = [{"family": f, "layout": str(i), "variant": v, "arm": a}
                for f in ("C1", "C3") for i in range(3) for v in (0, 1) for a in ("G", "U")]
        rows = [dict(r, status="completed", success=r["arm"] == "G") for r in plan]
        rows.pop()
        result = summarize(rows, plan, contrasts=(("G", "U"),), draws=100)
        self.assertEqual(result["unrun_episodes"], 1)
        self.assertEqual(result["contrasts"]["G minus U"]["family_balanced_difference"], 1)
        self.assertEqual(result["arms"]["U"]["families"]["C3"]["complete_pairs"], 2)

    def test_errors_and_duplicates(self):
        p = {"family": "C1", "layout": "x", "variant": 0, "arm": "G"}
        r = dict(p, status="error", success=True)
        self.assertEqual(summarize([r], [p], draws=2)["arms"]["G"]["families"]["C1"]["successes"], 0)
        with self.assertRaises(ValueError):
            summarize([r, r], [p], draws=2)

    def test_quantile_and_empty_audit(self):
        self.assertEqual(quantile([0, 10], .5), 5)
        self.assertEqual(analyze([])["generations"], 0)


if __name__ == "__main__":
    unittest.main()
