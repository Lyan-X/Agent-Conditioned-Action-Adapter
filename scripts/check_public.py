"""Scan staged, tracked or outgoing Git content for common disclosure risks.

This check complements a manual review of research provenance and licenses.
"""
import argparse
import re
import subprocess
from pathlib import Path


def git(*args):
    return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL)


PATTERNS = {
    "credential": re.compile(r"\b(?:gh[pousr]_|github_pat_|sk-)[A-Za-z0-9_-]{20,}\b"),
    "private key": re.compile(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----"),
    "private path": re.compile(r"(?i)(?:[a-z]:[\\/](?:users|develop)[\\/]|/" + r"data/[^/\s]+/|/" + r"home/[^/\s]+/)"),
    "private address": re.compile(r"(?<![\d.])(?:10\.(?:\d{1,3}\.){2}\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})(?![\d.])"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
}
RESTRICTED = {".safetensors", ".pt", ".pth", ".pkl", ".npz", ".key", ".pem"}


def inspect(name, data):
    path = Path(name)
    issues = []
    if path.suffix.lower() in RESTRICTED or path.name in {".env", ".netrc", "id_rsa", "id_ed25519"}:
        issues.append("restricted artifact")
    if b"\0" not in data:
        text = data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
        # Exact package pins can look like IPv4 addresses, for example a CUDA
        # library version. Remove only full requirement lines for the address
        # check in version locks. All other patterns still inspect the full text.
        address_text = text
        if path.suffix == ".lock" and path.parent.name == "requirements":
            address_text = re.sub(r"(?m)^[A-Za-z0-9][A-Za-z0-9._-]*==[0-9]+(?:[.][0-9]+)+(?:[+][A-Za-z0-9._-]+)?[ \t]*$", "", text)
        issues.extend(label for label, pattern in PATTERNS.items()
                      if pattern.search(address_text if label == "private address" else text))
    return issues


def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--staged", action="store_true")
    mode.add_argument("--tracked", action="store_true")
    mode.add_argument("--revision")
    p.add_argument("--base")
    args = p.parse_args()
    entries = []
    if args.staged:
        names = git("diff", "--cached", "--name-only", "--diff-filter=ACM", "-z").decode().split("\0")
        entries = [(name, git("show", ":" + name)) for name in names if name]
    elif args.tracked:
        names = git("ls-files", "-z").decode().split("\0")
        entries = [(name, Path(name).read_bytes()) for name in names if name and Path(name).is_file()]
    else:
        revision = git("rev-parse", args.revision + "^{commit}").decode().strip()
        spec = args.base + ".." + revision if args.base and set(args.base) != {"0"} else revision
        commits = git("rev-list", "--reverse", spec).decode().splitlines()
        for commit in commits:
            names = git("diff-tree", "--root", "-r", "-m", "--no-commit-id", "--name-only",
                        "--diff-filter=ACM", "-z", commit).decode().split("\0")
            for name in sorted(set(names) - {""}):
                entries.append((name, git("show", commit + ":" + name)))
    findings = [(name, issue) for name, data in entries for issue in inspect(name, data)]
    for name, issue in findings:
        print(name, issue)
    print("Public content check:", len(entries), "entries,", len(findings), "findings")
    raise SystemExit(1 if findings else 0)


if __name__ == "__main__":
    main()
