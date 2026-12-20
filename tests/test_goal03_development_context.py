import copy
import unittest

from acaa_goal03 import context_runtime as runtime, development_context as dev
from acaa_goal03.libero_cases import EVALUATION, VALIDATION


class DevelopmentContextTests(unittest.TestCase):
    def setUp(self):
        self.registry = {"validation_candidates": [list(x) for x in VALIDATION],
                         "evaluation_candidates": [list(x) for x in EVALUATION]}
        self.exclusions = dev.development_exclusions()
        relations = [{"target": "initial"}]
        self.rows = [{"task_id": t, "state_id": s, "initial_state_sha256": "a" * 64,
                      "initial_observation_sha256": "b" * 64, "s2_image_sha256": "c" * 64,
                      "initial_relation_audit": relations,
                      "initial_relations_sha256": runtime.canonical_json_hash(relations)}
                     for t, s in VALIDATION]
        self.manifest = {"schema": 1, "split": "validation", "status": "development",
                         "registry_sha256": runtime.canonical_json_hash(self.registry),
                         "exclusions_sha256": runtime.canonical_json_hash(self.exclusions),
                         "layouts": self.rows}

    def test_registered_development_only(self):
        self.assertEqual(dev.validate_development_manifest(self.manifest, self.registry,
                         exclusions=self.exclusions), self.rows)
        with self.assertRaises(ValueError):
            dev.validate_development_exclusions(self.exclusions, [{"task_id": EVALUATION[0][0],
                                                                  "state_id": EVALUATION[0][1]}])
        with self.assertRaises(ValueError):
            dev.validate_development_manifest(dict(self.manifest, split="evaluation_candidate"),
                                              self.registry, exclusions=self.exclusions)
        with self.assertRaises(ValueError):
            dev.validate_development_manifest(self.manifest, self.registry, {}, self.exclusions)

    def test_tampered_registry_exclusions_and_relations_fail(self):
        for field in ("registry_sha256", "exclusions_sha256"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                dev.validate_development_manifest(dict(self.manifest, **{field: "0" * 64}),
                                                  self.registry, exclusions=self.exclusions)
        changed = copy.deepcopy(self.manifest)
        changed["layouts"][0]["initial_relation_audit"] = [{"target": "changed"}]
        with self.assertRaises(ValueError):
            dev.validate_development_manifest(changed, self.registry, exclusions=self.exclusions)
        with self.assertRaises(ValueError):
            dev.validate_development_exclusions(dict(self.exclusions, state_sha256=["a" * 64]), self.rows)

    def test_scope_restores_historical_validators_on_error(self):
        original = runtime.validate_exclusions, runtime.validate_manifest
        with self.assertRaises(RuntimeError):
            with dev.development_scope():
                self.assertIs(runtime.validate_manifest, dev.validate_development_manifest)
                raise RuntimeError()
        self.assertEqual((runtime.validate_exclusions, runtime.validate_manifest), original)


if __name__ == "__main__":
    unittest.main()