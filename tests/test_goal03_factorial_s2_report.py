import unittest
from acaa_goal03.factorial_s2_report import aggregate,cell_key


class FactorialReportTests(unittest.TestCase):
    def test_full_pairs_and_transition(self):
        cells,labels={},{}
        for t in (0,1):
            for d in (0,1):
                for arm in ("G","G+"):
                    key=cell_key(7,t,d,arm)
                    cells[key]={"clean_trace":True,"model_seconds":1,"tool_seconds":0,"status":"completed"}
                    labels[key]={"label":"F" if arm=="G" and t==0 else "P"}
        result=aggregate(cells,labels,[7])
        self.assertEqual(result["arms"]["G"]["target_pairs_complete"],0)
        self.assertEqual(result["arms"]["G+"]["four_cell_frames_complete"],1)
        self.assertEqual(result["paired_completeness_transitions"]["G_false_Gplus_true"],2)

    def test_missing_review_rejected(self):
        with self.assertRaises(ValueError):
            aggregate({"cell":{}},{},[1])


if __name__=="__main__":
    unittest.main()
