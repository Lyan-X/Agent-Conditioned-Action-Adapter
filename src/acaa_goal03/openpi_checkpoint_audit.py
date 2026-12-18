"""Read-only inventory for the official OpenPI pi05_libero GCS checkpoint.

Only metadata is fetched. Local files are opened only when their size matches
a locked object. GCS CRC32C checks integrity, not cryptographic authenticity.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import stat
import urllib.parse
import urllib.request

PREFIX = "checkpoints/pi05_libero/"
API = "https://storage.googleapis.com/storage/v1/b/openpi-assets/o"


def fetch_objects():
    items, token = [], None
    seen_tokens = set()
    while True:
        query = {"prefix": PREFIX, "maxResults": "1000",
                 "fields": "items(name,size,md5Hash,crc32c,generation),nextPageToken"}
        if token:
            query["pageToken"] = token
        with urllib.request.urlopen(API + "?" + urllib.parse.urlencode(query), timeout=30) as response:
            page = json.load(response)
        items.extend(page.get("items", []))
        token = page.get("nextPageToken")
        if not token:
            break
        if token in seen_tokens:
            raise ValueError("Repeated page token")
        seen_tokens.add(token)
    return validate_objects(items)


def validate_objects(items):
    result, names = [], set()
    for item in items:
        name, generation = item["name"], item["generation"]
        size = int(item["size"])
        crc = item["crc32c"]
        if (not name.startswith(PREFIX) or name in names or size < 0
                or not str(generation).isdigit()
                or len(base64.b64decode(crc, validate=True)) != 4):
            raise ValueError("Invalid checkpoint object metadata")
        names.add(name)
        result.append({"name": name, "size": size, "generation": str(generation),
                       "crc32c": crc, "md5Hash": item.get("md5Hash")})
    if not result:
        raise ValueError("Empty checkpoint listing")
    return sorted(result, key=lambda item: item["name"])


def _crc_table():
    result = []
    for value in range(256):
        for _ in range(8):
            value = (value >> 1) ^ (0x82F63B78 if value & 1 else 0)
        result.append(value)
    return result


CRC_TABLE = _crc_table()


def fingerprint(path, expected):
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        identity = lambda st: (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
        if not stat.S_ISREG(before.st_mode) or identity(before) != identity(expected):
            raise ValueError("Candidate changed before hashing")
        sha, crc = hashlib.sha256(), 0xFFFFFFFF
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(chunk)
            for value in chunk:
                crc = CRC_TABLE[(crc ^ value) & 255] ^ (crc >> 8)
        if identity(os.fstat(stream.fileno())) != identity(before):
            raise ValueError("Candidate changed during hashing")
    crc_bytes = (crc ^ 0xFFFFFFFF).to_bytes(4, "big")
    return {"sha256": sha.hexdigest(), "crc32c": base64.b64encode(crc_bytes).decode("ascii")}


def git_lfs_allowed(parts, directory):
    if ".git" not in parts:
        return True
    suffix = parts[parts.index(".git") + 1:]
    return (directory and suffix in ((), ("lfs",))) or suffix[:2] == ("lfs", "objects")


def scan(root, objects, include_paths=False):
    objects = validate_objects(objects)
    root = Path(root).resolve(strict=True)
    device = root.stat().st_dev
    sizes = {}
    for obj in objects:
        sizes.setdefault(obj["size"], []).append(obj)
    report = {"regular_files_seen": 0, "size_candidates": 0, "files_hashed": 0,
              "errors": 0, "symlinks_skipped": 0, "other_filesystems_skipped": 0,
              "matches": []}

    def onerror(_):
        report["errors"] += 1

    for folder, dirs, names in os.walk(root, topdown=True, followlinks=False, onerror=onerror):
        kept = []
        for name in dirs:
            path = Path(folder) / name
            try:
                st = path.lstat()
                if stat.S_ISLNK(st.st_mode):
                    report["symlinks_skipped"] += 1
                elif st.st_dev != device:
                    report["other_filesystems_skipped"] += 1
                elif git_lfs_allowed(path.relative_to(root).parts, True):
                    kept.append(name)
            except OSError:
                report["errors"] += 1
        dirs[:] = kept
        for name in names:
            path = Path(folder) / name
            try:
                st = path.lstat()
                if stat.S_ISLNK(st.st_mode):
                    report["symlinks_skipped"] += 1
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                if not git_lfs_allowed(path.relative_to(root).parts, False):
                    continue
                if st.st_dev != device:
                    report["other_filesystems_skipped"] += 1
                    continue
                report["regular_files_seen"] += 1
                if st.st_size not in sizes:
                    continue
                report["size_candidates"] += 1
                fp = fingerprint(path, st)
                report["files_hashed"] += 1
                for obj in sizes[st.st_size]:
                    if fp["crc32c"] == obj["crc32c"]:
                        match = dict(fp, name=obj["name"], size=st.st_size)
                        if include_paths:
                            match["relative_path"] = str(path.relative_to(root))
                        report["matches"].append(match)
            except (OSError, ValueError):
                report["errors"] += 1
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", required=True)
    parser.add_argument("--root")
    parser.add_argument("--check-upstream", action="store_true")
    parser.add_argument("--include-paths", action="store_true")
    args = parser.parse_args()
    lock = json.loads(Path(args.lock).read_text(encoding="utf-8"))
    objects = validate_objects(lock["objects"])
    if args.check_upstream and fetch_objects() != objects:
        raise SystemExit("Upstream object metadata differs from the lock")
    result = {"object_count": len(objects), "bytes": sum(x["size"] for x in objects)}
    if args.root:
        result["inventory"] = scan(args.root, objects, args.include_paths)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
