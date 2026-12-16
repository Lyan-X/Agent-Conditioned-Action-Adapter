"""Publish reviewed, explicitly listed research files with a normal Git push."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT_FILES = {"README.md", "CITATION.cff", "FINAL_REPORT.md", "FINAL_ACCEPTANCE.md",
              "NEXT_RESEARCH_DECISION.md", "METRICS.csv", "checksums.sha256",
              "pyproject.toml", "literature_registry.bib", ".gitignore", ".gitattributes"}
PUBLIC_DIRS = {"research", "paper", "scripts", "src", "tests", "requirements", "tests", ".github", ".githooks"}


def public_paths(root, files):
    result = []
    for value in files:
        supplied = Path(value)
        path = (root / supplied).resolve()
        if not path.is_relative_to(root) or supplied.is_absolute() or not path.is_file():
            raise ValueError("Only existing project files may be published")
        relative = path.relative_to(root)
        if path != root / supplied or (relative.name not in ROOT_FILES if len(relative.parts) == 1
                                        else relative.parts[0] not in PUBLIC_DIRS):
            raise ValueError("File is outside the public project paths")
        name = relative.as_posix()
        if name in result:
            raise ValueError("Duplicate file")
        result.append(name)
    return result


def run(root, *args, check=True):
    return subprocess.run(args, cwd=root, check=check, capture_output=True, text=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--files", nargs="+", required=True)
    parser.add_argument("--message", required=True)
    parser.add_argument("--author-name", required=True)
    parser.add_argument("--author-email", required=True)
    parser.add_argument("--reviewed", action="store_true", required=True,
                        help="Confirm the staged material was reviewed for provenance and licensing")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    paths = public_paths(root, args.files)
    if run(root, "git", "branch", "--show-current").stdout.strip() != "main":
        raise SystemExit("Publish from the main branch")
    if run(root, "git", "diff", "--cached", "--quiet", check=False).returncode != 0:
        raise SystemExit("The Git index must be clean")
    run(root, "git", "fetch", "origin", "main")
    if run(root, "git", "rev-parse", "HEAD").stdout != run(root, "git", "rev-parse", "origin/main").stdout:
        raise SystemExit("Reconcile local and remote main before publishing")
    staged = False
    committed = False
    try:
        run(root, "git", "add", "--", *paths)
        staged = True
        if run(root, "git", "diff", "--cached", "--quiet", check=False).returncode == 0:
            print("No substantive changes to publish")
            return
        run(root, "git", "diff", "--cached", "--check")
        scan = run(root, sys.executable, "scripts/check_public.py", "--staged")
        print(scan.stdout.strip())
        run(root, "git", "-c", "user.name=" + args.author_name, "-c", "user.email=" + args.author_email,
            "commit", "-m", args.message)
        committed = True
        scan = run(root, sys.executable, "scripts/check_public.py", "--revision", "HEAD", "--base", "origin/main")
        print(scan.stdout.strip())
        run(root, "git", "-c", "core.hooksPath=.githooks", "push", "origin", "HEAD:refs/heads/main")
        print("Published", run(root, "git", "rev-parse", "HEAD").stdout.strip())
    except subprocess.CalledProcessError as exc:
        if staged and not committed:
            run(root, "git", "restore", "--staged", "--", *paths, check=False)
        print(exc.stdout or "", file=sys.stderr)
        print(exc.stderr or "", file=sys.stderr)
        if committed:
            print("The local commit remains intact. Inspect it before retrying a normal push.", file=sys.stderr)
        raise SystemExit(exc.returncode or 1)


if __name__ == "__main__":
    main()
