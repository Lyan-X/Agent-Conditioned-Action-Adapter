"""Verify the frozen Stage 1 evidence listed in checksums.sha256."""
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    failures = []
    count = 0
    for line in (ROOT / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        digest, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            failures.append(name)
            continue
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
        count += 1
        if h.hexdigest() != digest:
            failures.append(name)
    for name in failures:
        print("Mismatch or missing:", name)
    print("Checked", count, "files,", len(failures), "failures")
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())
