import hashlib
import os
from pathlib import Path
import tempfile
import unittest

from acaa_goal03.checkpoint_inventory import scan


class InventoryTests(unittest.TestCase):
    def test_only_matching_size_is_hashed_and_paths_are_opt_in(self):
        data = b"official"
        lock = [{"name": "model", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "renamed").write_bytes(data)
            (root / "other").write_bytes(b"short")
            (root / "same_size_wrong").write_bytes(b"XXXXXXXX")
            result = scan(root, lock, minimum=1)
            self.assertEqual(result["size_candidates"], 2)
            self.assertEqual(result["files_hashed"], 2)
            self.assertEqual(len(result["matches"]), 1)
            self.assertNotIn("relative_path", result["matches"][0])
            detailed = scan(root, lock, include_paths=True, minimum=1)
            self.assertEqual(detailed["matches"][0]["relative_path"], "renamed")

    def test_git_lfs_objects_are_scanned_without_opening_git_metadata(self):
        data = b"official"
        lock = [{"name": "model", "bytes": 8, "sha256": hashlib.sha256(data).hexdigest()}]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lfs = root / ".git/lfs/objects"
            lfs.mkdir(parents=True)
            (lfs / "content-address").write_bytes(data)
            (root / ".git/config").write_bytes(data)
            (root / ".git/objects").mkdir()
            (root / ".git/objects/ignored").write_bytes(data)
            result = scan(root, lock, include_paths=True, minimum=1)
            self.assertEqual(result["size_candidates"], 1)
            self.assertEqual(len(result["matches"]), 1)
            self.assertEqual(Path(result["matches"][0]["relative_path"]), lfs.relative_to(root) / "content-address")

    @unittest.skipIf(os.name == "nt", "symlink creation may require privileges")
    def test_symlinks_are_not_followed(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outside:
            root = Path(tmp)
            target = Path(outside) / "outside"
            target.write_bytes(b"official")
            (root / "link").symlink_to(target)
            lock = [{"name": "model", "bytes": 8, "sha256": hashlib.sha256(b"official").hexdigest()}]
            result = scan(root, lock, minimum=1)
            self.assertEqual(result["symlinks_skipped"], 1)
            self.assertEqual(result["matches"], [])


if __name__ == "__main__":
    unittest.main()
