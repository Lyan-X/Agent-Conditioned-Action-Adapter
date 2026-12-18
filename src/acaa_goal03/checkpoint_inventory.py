"""Read-only inventory of locked checkpoint files under one authorized root.

Only regular files matching a locked large-file size are opened for hashing.
Symlinks and other filesystems are never followed.
"""
import argparse
import base64
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import stat

MIN_BYTES = 10 * 1024 * 1024


def hash_candidate(path, expected):
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or identity(before) != identity(expected):
            raise ValueError("Candidate changed before hashing")
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
        after = os.fstat(stream.fileno())
        if identity(after) != identity(before):
            raise ValueError("Candidate changed during hashing")
        return digest.hexdigest()


def identity(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def git_directory_allowed(parts):
    """Traverse Git LFS objects, while excluding Git metadata and packs."""
    if ".git" not in parts:
        return True
    suffix = parts[parts.index(".git") + 1:]
    return not suffix or suffix == ("lfs",) or suffix[:2] == ("lfs", "objects")


def scan(root, files, include_paths=False, minimum=MIN_BYTES):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Root must be a directory")
    device = root.stat().st_dev
    by_size = defaultdict(list)
    for item in files:
        if item["bytes"] >= minimum and item.get("sha256"):
            by_size[item["bytes"]].append((item["name"], item["sha256"]))
    if not by_size:
        raise ValueError("No eligible locked files")
    result = {"minimum_bytes": minimum, "locked_files_checked": sum(map(len, by_size.values())),
              "regular_files_seen": 0, "size_candidates": 0, "files_hashed": 0,
              "errors": 0, "symlinks_skipped": 0, "other_filesystems_skipped": 0, "matches": []}
    cache = {}

    def error(_):
        result["errors"] += 1

    for folder, dirs, names in os.walk(root, topdown=True, followlinks=False, onerror=error):
        kept = []
        for name in dirs:
            p = Path(folder) / name
            try:
                st = p.lstat()
                if stat.S_ISLNK(st.st_mode):
                    result["symlinks_skipped"] += 1
                elif st.st_dev != device:
                    result["other_filesystems_skipped"] += 1
                elif git_directory_allowed(p.relative_to(root).parts):
                    kept.append(name)
            except OSError:
                result["errors"] += 1
        dirs[:] = kept
        for name in names:
            p = Path(folder) / name
            parts = p.parent.relative_to(root).parts
            if ".git" in parts and parts[parts.index(".git") + 1:][:2] != ("lfs", "objects"):
                continue
            try:
                st = p.lstat()
                if stat.S_ISLNK(st.st_mode):
                    result["symlinks_skipped"] += 1
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                if st.st_dev != device:
                    result["other_filesystems_skipped"] += 1
                    continue
                result["regular_files_seen"] += 1
                if st.st_size not in by_size:
                    continue
                result["size_candidates"] += 1
                key = identity(st)
                if key not in cache:
                    cache[key] = hash_candidate(p, st)
                    result["files_hashed"] += 1
                digest = cache[key]
                for official_name, expected in by_size[st.st_size]:
                    if digest == expected:
                        match = {"name": official_name, "sha256": digest, "bytes": st.st_size}
                        if include_paths:
                            match["relative_path"] = str(p.relative_to(root))
                        result["matches"].append(match)
            except (OSError, ValueError):
                result["errors"] += 1
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--lock")
    source.add_argument("--lock-b64")
    p.add_argument("--include-paths", action="store_true")
    a = p.parse_args()
    if a.lock:
        lock = json.loads(Path(a.lock).read_text(encoding="utf8"))
    else:
        lock = json.loads(base64.b64decode(a.lock_b64, validate=True))
    print(json.dumps(scan(a.root, lock["files"], a.include_paths), sort_keys=True))


if __name__ == "__main__":
    main()
