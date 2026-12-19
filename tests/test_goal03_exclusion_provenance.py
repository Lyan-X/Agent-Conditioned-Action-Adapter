import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from acaa_goal03.context_runtime import canonical_json_hash, validate_exclusions
from acaa_goal03.exclusion_provenance import SCHEME, SCOPES, verify_bundle
from acaa_goal03.verified_openvla import guarded_validator, parse_launch


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf8")
    return {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


class ExclusionProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        sources, layouts, states = {}, [], []
        self.ledgers = {}
        for i, scope in enumerate(sorted(SCOPES)):
            layout, state = "libero_spatial_t%d_s0" % i, sha("state-" + scope)
            artifact = save(self.root / (scope + "_source.json"), {"inventory": [layout, state]})
            ledger = {"schema": 1, "scope": scope, "identity_scheme": SCHEME,
                      "complete": True, "mapping_notes": "Synthetic test inventory, one entry.",
                      "source_artifacts": [artifact],
                      "records": [{"layout_id": layout, "state_sha256": state}]}
            sources[scope] = save(self.root / (scope + "_ledger.json"), ledger)
            self.ledgers[scope] = ledger
            layouts.append(sha(layout))
            states.append(state)
        self.bundle = self.root / "bundle.json"
        self.header = {"schema": 1, "identity_scheme": SCHEME, "sources": sources}
        save(self.bundle, self.header)
        self.exclusions = {"scope": sorted(SCOPES), "layout_sha256": layouts,
                           "state_sha256": states}
        self.rows = [{"task_id": 3, "state_id": 4, "initial_state_sha256": sha("new")}]

    def update_ledger(self, scope):
        self.header["sources"][scope] = save(self.root / (scope + "_ledger.json"), self.ledgers[scope])
        save(self.bundle, self.header)

    def test_valid_bundle_and_legacy_empty_gap(self):
        result = verify_bundle(self.bundle, self.exclusions, self.rows)
        self.assertEqual(result["layout_count"], 4)
        empty = {"scope": sorted(SCOPES), "layout_sha256": [], "state_sha256": []}
        validate_exclusions(empty, self.rows)
        with self.assertRaises(ValueError):
            verify_bundle(self.bundle, empty, self.rows)

    def test_legacy_namespaced_layout(self):
        record = self.ledgers["stage1"]["records"][0]
        old = record["layout_id"]
        record["layout_id"] = "stage1:task0_scene0"
        self.exclusions["layout_sha256"].remove(sha(old))
        self.exclusions["layout_sha256"].append(sha(record["layout_id"]))
        self.update_ledger("stage1")
        self.assertEqual(verify_bundle(self.bundle, self.exclusions, self.rows)["layout_count"], 4)

    def test_missing_scope(self):
        del self.header["sources"]["residual"]
        save(self.bundle, self.header)
        with self.assertRaises(ValueError):
            verify_bundle(self.bundle, self.exclusions, self.rows)

    def test_tampered_source_and_ledger(self):
        source = self.root / "stage1_source.json"
        original = source.read_bytes()
        source.write_text("changed", encoding="utf8")
        with self.assertRaises(ValueError):
            verify_bundle(self.bundle, self.exclusions, self.rows)
        source.write_bytes(original)
        (self.root / "stage1_ledger.json").write_text("changed", encoding="utf8")
        with self.assertRaises(ValueError):
            verify_bundle(self.bundle, self.exclusions, self.rows)

    def test_empty_incomplete_and_duplicate_ledgers(self):
        ledger = self.ledgers["stage1"]
        original = ledger["records"][:]
        for records in ([], original + original):
            ledger["records"] = records
            self.update_ledger("stage1")
            with self.assertRaises(ValueError):
                verify_bundle(self.bundle, self.exclusions, self.rows)
        ledger["records"] = original
        ledger["complete"] = False
        self.update_ledger("stage1")
        with self.assertRaises(ValueError):
            verify_bundle(self.bundle, self.exclusions, self.rows)

    def test_path_traversal(self):
        self.header["sources"]["stage1"]["path"] = "../stage1_ledger.json"
        save(self.bundle, self.header)
        with self.assertRaises(ValueError):
            verify_bundle(self.bundle, self.exclusions, self.rows)

    def test_overlap_by_layout_or_state(self):
        for row in ({"task_id": 0, "state_id": 0, "initial_state_sha256": sha("new")},
                    {"task_id": 3, "state_id": 4, "initial_state_sha256": self.exclusions["state_sha256"][0]}):
            with self.assertRaises(ValueError):
                verify_bundle(self.bundle, self.exclusions, [row])

    def test_candidate_needs_state_fingerprint(self):
        with self.assertRaises(ValueError):
            verify_bundle(self.bundle, self.exclusions, [{"task_id": 3, "state_id": 4}])

    def test_launch_requires_provenance_for_locked_evaluation(self):
        manifest = self.root / "manifest.json"
        exclusions = self.root / "exclusions.json"
        save(manifest, {"split": "evaluation_candidate", "status": "locked_evaluation",
                        "layouts": self.rows, "exclusions_sha256": canonical_json_hash(self.exclusions)})
        save(exclusions, self.exclusions)
        base = ["--arm", "U", "--context-manifest", str(manifest), "--exclusions", str(exclusions)]
        with self.assertRaises(ValueError):
            parse_launch(base)
        args, forwarded = parse_launch(base + ["--exclusion-evidence=" + str(self.bundle), "--execute"])
        self.assertEqual(args.arm, "U")
        self.assertEqual(forwarded, base + ["--execute"])

    def test_launch_rejects_abbreviations_duplicates_and_sealed_native_states(self):
        for argv in (["--arm", "B0", "--states", "4"], ["--arm", "B0", "--arm", "B1"],
                     ["--arm", "B0", "--context-mani", "x"]):
            with self.assertRaises(ValueError):
                parse_launch(argv)
        _, forwarded = parse_launch(["--arm", "B0", "--states", "0,1", "--reserved-uuid", "a",
                                     "--reserved-uuid", "b"])
        self.assertEqual(forwarded[-1], "b")

    def test_runtime_guard_rechecks_actual_inputs(self):
        guarded = guarded_validator(lambda *args: "ok", self.bundle)
        manifest = {"split": "evaluation_candidate", "status": "locked_evaluation", "layouts": self.rows}
        self.assertEqual(guarded(manifest, {}, exclusions=self.exclusions), "ok")
        changed = dict(self.exclusions, state_sha256=[])
        with self.assertRaises(ValueError):
            guarded(manifest, {}, exclusions=changed)


if __name__ == "__main__":
    unittest.main()
