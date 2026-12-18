"""Run only the preregistered cross-skill procedural CPU validation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "research/goal03_language/CROSS_SKILL_FREEZE.json"


def verify_manifest(manifest, root=ROOT):
    if manifest["schema"] != 1 or manifest["validation_seeds"] != [3300421, 3300422, 3300423]:
        raise ValueError("Unexpected validation plan")
    for name, expected in manifest["sha256_lf"].items():
        path = (root / name).resolve()
        if root.resolve() not in path.parents:
            raise ValueError("Invalid manifest path")
        actual = hashlib.sha256(path.read_text(encoding="utf-8-sig").encode("utf-8")).hexdigest()
        if actual != expected:
            raise ValueError("Frozen file changed: " + name)


def main():
    p = argparse.ArgumentParser()
    for name in ("libero-source", "candidate-dir", "config-dir", "output"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    verify_manifest(manifest)
    from acaa_goal03 import physics_cross_skill_v4
    sys.argv = [sys.argv[0], "--libero-source", a.libero_source,
                "--candidate-dir", a.candidate_dir, "--config-dir", a.config_dir,
                "--output", a.output, "--registry", str(ROOT / "research/goal03_language/candidate_registry.json"),
                "--seeds", *map(str, manifest["validation_seeds"])]
    physics_cross_skill_v4.main()


if __name__ == "__main__":
    main()
