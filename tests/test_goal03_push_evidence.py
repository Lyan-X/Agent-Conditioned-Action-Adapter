import json
from pathlib import Path
import tempfile
import unittest
from acaa_goal03 import push_agent_evidence as e

class PushEvidenceTest(unittest.TestCase):
    def test_language_screen(self):
        self.assertEqual(e.semantic("Push the plate to the front of the stove.",0),"complete")
        self.assertEqual(e.semantic("Push the black bowl to the front of the stove.",1),"complete")
        self.assertEqual(e.semantic("Push the plate to the front of the stove.",1),"wrong_target")
        self.assertEqual(e.semantic("Do not push the plate.",0),"review")
        self.assertEqual(e.semantic("",0),"no_text")

    def test_export_rejects_unknown_fields_and_missing_pairs(self):
        rows=[{"type":"push_agent_episode","family":"F","variant":v,"mode":"oracle",
               "status":"completed","success":True,"trace":[]} for v in (0,1)]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            raw=("\n".join(map(json.dumps,rows))+"\n").encode()
            result=e.export(raw,p/"episodes.gz",p/"manifest.json","oracle")
            self.assertEqual(result["rows"],2)
            with self.assertRaises(ValueError):
                e.export((json.dumps(rows[0])+"\n").encode(),p/"bad.gz",p/"bad.json","oracle")
            rows[0]["unknown"]="x"
            with self.assertRaises(ValueError):
                e.export(("\n".join(map(json.dumps,rows))).encode(),p/"bad.gz",p/"bad.json","oracle")

    def test_export_rejects_private_text(self):
        rows=[{"type":"push_agent_episode","family":"F","variant":v,"mode":"oracle",
               "text":"/data/private","trace":[]} for v in (0,1)]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            with self.assertRaises(ValueError):
                e.export(("\n".join(map(json.dumps,rows))).encode(),p/"bad.gz",p/"bad.json","oracle")
