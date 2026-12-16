"""Resolve recorded normalized source hashes to public Git revisions."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess


def normalized_sha(data):
    text = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def git(*args, check=True):
    return subprocess.run(["git", *args], capture_output=True, check=check)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("research/runs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    commits = git("rev-list", "--all", "--reverse").stdout.decode().splitlines()

    @lru_cache(maxsize=None)
    def at_revision(commit, path):
        result = git("show", commit + ":" + path, check=False)
        return normalized_sha(result.stdout) if result.returncode == 0 else None

    @lru_cache(maxsize=None)
    def resolve(fingerprint):
        files = json.loads(fingerprint)
        if not files:
            return None
        for commit in commits:
            if all(at_revision(commit, path) == digest for path, digest in files.items()):
                return commit
        raise ValueError("Recorded source snapshot has no matching public commit")

    entries = {}
    for path in sorted(args.runs.glob("STAGE1_*_rollouts.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        result = {}
        for field, key in (("source_sha256_normalized_utf8", "original_source_commit"),
                           ("diagnostic_source_sha256_normalized_utf8", "repeat_source_commit")):
            source = report.get(field)
            result[key] = resolve(json.dumps(source, sort_keys=True)) if source else None
        entries[path.name] = result
    if not entries:
        raise ValueError("No Stage 1 rollout reports found")
    output = {"method": "First public commit containing every recorded normalized source hash",
              "missing": "Null means the corresponding source hashes were not recorded",
              "runs": entries}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")
    print("Mapped", len(entries), "rollout reports")


if __name__ == "__main__":
    main()
