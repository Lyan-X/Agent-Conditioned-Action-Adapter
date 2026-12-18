import base64
import tempfile
import unittest
from pathlib import Path

from acaa_goal03.openpi_checkpoint_audit import fingerprint, scan, validate_objects


class OpenPiCheckpointAuditTests(unittest.TestCase):
    def test_crc32c_standard_vector_and_size_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "renamed"
            data.write_bytes(b"123456789")
            fp = fingerprint(data, data.stat())
            self.assertEqual(fp["crc32c"], base64.b64encode(bytes.fromhex("e3069283")).decode())
            (root / "wrong").write_bytes(b"abcdefghi")
            (root / "short").write_bytes(b"x")
            obj = {"name": "checkpoints/pi05_libero/params/file", "size": 9,
                   "generation": "123", "crc32c": fp["crc32c"]}
            result = scan(root, [obj])
            self.assertEqual(result["size_candidates"], 2)
            self.assertEqual(result["files_hashed"], 2)
            self.assertEqual(len(result["matches"]), 1)
            self.assertNotIn("relative_path", result["matches"][0])
            self.assertEqual(scan(root, [obj], True)["matches"][0]["relative_path"], "renamed")

    def test_git_lfs_objects_are_included_without_git_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / ".git/lfs/objects"
            folder.mkdir(parents=True)
            (folder / "object").write_bytes(b"123456789")
            (root / ".git/config").write_bytes(b"123456789")
            obj = {"name": "checkpoints/pi05_libero/params/file", "size": 9,
                   "generation": "123", "crc32c": "4waSgw=="}
            result = scan(root, [obj], True)
            self.assertEqual(result["size_candidates"], 1)
            self.assertEqual(len(result["matches"]), 1)
            self.assertEqual(Path(result["matches"][0]["relative_path"]), Path(".git/lfs/objects/object"))

    def test_rejects_invalid_or_duplicate_metadata(self):
        obj = {"name": "checkpoints/pi05_libero/params/file", "size": 1,
               "generation": "123", "crc32c": "AAAAAA=="}
        for entries in ([], [obj, obj], [dict(obj, name="other")],
                        [dict(obj, crc32c="AA==")], [dict(obj, generation="unknown")]):
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                validate_objects(entries)


if __name__ == "__main__":
    unittest.main()
