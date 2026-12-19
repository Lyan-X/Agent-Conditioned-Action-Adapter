import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_goal03_configured_caches import validate


class ConfiguredCacheAuditTests(unittest.TestCase):
    def locks(self):
        return {"oft": {"revision": "a" * 40, "files": [{"name": "model.bin", "bytes": 1}]},
                "pi": {"objects": [{"name": "checkpoints/pi05_libero/params/a", "size": "1"}]}}

    def test_valid(self):
        validate(self.locks())

    def test_rejects_traversal_and_wrong_prefix(self):
        for group, key, name in (("oft", "files", "../private"),
                                 ("pi", "objects", "checkpoints/pi05_libero/../private"),
                                 ("pi", "objects", "another/checkpoint")):
            locks = self.locks()
            locks[group][key][0]["name"] = name
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate(locks)

    def test_rejects_invalid_revision_and_duplicates(self):
        locks = self.locks()
        locks["oft"]["revision"] = "main"
        with self.assertRaises(ValueError):
            validate(locks)
        locks = self.locks()
        locks["oft"]["files"] *= 2
        with self.assertRaises(ValueError):
            validate(locks)
