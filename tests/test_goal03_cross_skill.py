import json
from pathlib import Path
import unittest

from acaa_goal03.cross_skill_report import summarize, wilson
from acaa_goal03.cross_skill_validate import verify_manifest
from acaa_goal03.skill_contexts import FAMILIES, SPECS, make_skill_case, reference, structured
from acaa_goal03.skill_s2_review import review

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research/goal03_language"


class CrossSkillTest(unittest.TestCase):
    def test_freeze_and_path_guard(self):
        freeze = json.loads((DATA / "CROSS_SKILL_FREEZE.json").read_text(encoding="utf-8"))
        verify_manifest(freeze)
        bad = dict(freeze, sha256_lf={"../outside": "0" * 64})
        with self.assertRaises(ValueError):
            verify_manifest(bad)
        with self.assertRaises(ValueError):
            verify_manifest(dict(freeze, validation_seeds=[1, 2, 3]))

    def test_symbolic_tools_and_history(self):
        for skill, spec in SPECS.items():
            for family in FAMILIES:
                for variant in (0, 1):
                    case = make_skill_case(skill, family, variant)
                    self.assertEqual(case.expected_target, spec.target)
                    self.assertEqual(case.expected_destination, spec.destinations[variant])
                    self.assertIn(spec.destinations[variant], reference(skill, variant))
                    if family == "C5":
                        self.assertIn(spec.destinations[1-variant], case.history[0][1])
                        with self.assertRaises(ValueError):
                            structured(case)
                    else:
                        target, dest, trace = structured(case)
                        self.assertEqual((target, dest), (case.expected_target, case.expected_destination))
                        self.assertEqual(len(trace), 1 if family == "C1" else 3)
        with self.assertRaises(ValueError):
            make_skill_case("unknown", "C1", 0)

    def test_frozen_cpu_summary(self):
        freeze = json.loads((DATA / "CROSS_SKILL_FREEZE.json").read_text(encoding="utf-8"))
        raw = (DATA / "runs/g03_20261218_cpu_cross_skill_validation_001.jsonl").read_text(encoding="utf-8-sig")
        rows = [json.loads(s) for s in raw.splitlines() if s.strip()]
        result = summarize(rows, freeze)
        self.assertEqual(result["attempts"], 18)
        self.assertFalse(result["integrity_issues"])
        self.assertEqual([result["skills"][s]["both_correct"] for s in ("pick", "drawer", "push")], [3, 3, 0])
        with self.assertRaises(ValueError):
            summarize(rows[:-1], freeze)
        with self.assertRaises(ValueError):
            summarize(rows + [rows[-1]], freeze)
        self.assertIsNone(wilson(0, 0))
        self.assertAlmostEqual(wilson(0, 3)[1], 0.561497, places=5)

    def test_semantic_audit_requires_exact_evidence(self):
        raw = (DATA / "runs/g03_20261218_211900_s2_cross_skill_002.jsonl").read_bytes()
        result = review(raw)
        self.assertEqual(len(result["records"]), 36)
        self.assertEqual(result["counts"]["G"], {"P": 10, "A": 5, "F": 3})
        self.assertEqual(result["counts"]["G+"], {"P": 10, "A": 5, "F": 3})
        with self.assertRaises(ValueError):
            review(raw + b" ")
