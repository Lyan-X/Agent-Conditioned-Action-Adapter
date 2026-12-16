"""Verify project-only policy archive structure and checksums."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from stage2_export_policies import KEYS


class PolicyArchiveTests(unittest.TestCase):
    def test_archive_contains_only_expected_seed_components(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = []
            for kind, keys in KEYS.items():
                folder = root / kind
                folder.mkdir()
                args += ["--" + kind, str(folder)]
                for seed in (7, 19, 31):
                    data = {key: torch.zeros(1) for key in keys}
                    data["seed"] = seed
                    torch.save(data, folder / f"seed_{seed}.pt")
            archive, manifest = root / "policies.zip", root / "manifest.json"
            subprocess.run([sys.executable, str(ROOT / "scripts/stage2_export_policies.py"), *args,
                            "--output", str(archive), "--manifest", str(manifest)],
                           check=True, capture_output=True)
            info = json.loads(manifest.read_text())
            self.assertEqual(len(info["entries"]), 12)
            self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), info["archive_sha256"])
            with zipfile.ZipFile(archive) as source:
                self.assertIsNone(source.testzip())
                for entry in info["entries"]:
                    data = source.read(entry["archive_name"])
                    self.assertEqual(hashlib.sha256(data).hexdigest(), entry["sha256"])


if __name__ == "__main__":
    unittest.main()
