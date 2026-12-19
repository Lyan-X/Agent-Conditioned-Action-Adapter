"""Supported OpenVLA launch entry point for new locked evaluations.

The original bridge remains unchanged for reproduction of historical runs.
"""
import argparse
from pathlib import Path
import sys

from .exclusion_provenance import read_object, verify_bundle

VALUE_OPTIONS = frozenset((
    "upstream", "transformers-source", "libero-source", "overlay", "output",
    "checkpoint", "lock", "context-manifest", "candidate-dir", "registry",
    "exclusions", "feasibility-evidence", "s2-records", "capture-dir",
    "project-root", "peer-project-root", "reserved-bytes", "gpu-index",
    "egl-index", "reserved-uuid", "suite", "task-ids", "states", "arm",
    "exclusion-evidence",
))
FLAGS = frozenset(("execute", "help"))


def parse_launch(argv):
    """Reject abbreviations and duplicate options before forwarding to the bridge."""
    seen = set()
    for token in argv:
        if token.startswith("--"):
            name = token[2:].split("=", 1)[0]
            if name not in VALUE_OPTIONS | FLAGS:
                raise ValueError("Unknown or abbreviated launch option: " + name)
            if name in seen and name != "reserved-uuid":
                raise ValueError("Duplicate launch option: " + name)
            seen.add(name)
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for name in ("arm", "context-manifest", "exclusions", "exclusion-evidence", "states"):
        parser.add_argument("--" + name)
    args, _ = parser.parse_known_args(argv)
    if not args.arm:
        raise ValueError("An explicit arm is required")
    if args.arm in ("B0", "B1"):
        states = (args.states or "0,1").split(",")
        if not states or any(s not in ("0", "1") for s in states):
            raise ValueError("Native regression uses only development states 0 and 1")
    elif args.arm != "CAPTURE":
        if not args.context_manifest or not args.exclusions:
            raise ValueError("Context launch requires a manifest and exclusions")
    if args.context_manifest:
        manifest = read_object(Path(args.context_manifest))
        kind = (manifest.get("split"), manifest.get("status"))
        if kind == ("evaluation_candidate", "locked_evaluation"):
            if args.arm in ("B0", "B1", "CAPTURE") or not args.exclusion_evidence or not args.exclusions:
                raise ValueError("Locked evaluation requires exclusion provenance")
            exclusions = read_object(Path(args.exclusions))
            verify_bundle(args.exclusion_evidence, exclusions, manifest.get("layouts"))
        elif kind != ("validation", "development"):
            raise ValueError("Unknown context split or status")
        elif args.exclusion_evidence:
            raise ValueError("Exclusion evidence is reserved for locked evaluation")
    elif args.exclusion_evidence:
        raise ValueError("Exclusion evidence requires a locked context manifest")
    cleaned = []
    skip = False
    for token in argv:
        if skip:
            skip = False
        elif token == "--exclusion-evidence":
            skip = True
        elif not token.startswith("--exclusion-evidence="):
            cleaned.append(token)
    return args, cleaned


def guarded_validator(original, evidence_path):
    def validate(manifest, registry, evidence=None, exclusions=None):
        if (manifest.get("split"), manifest.get("status")) == ("evaluation_candidate", "locked_evaluation"):
            if not evidence_path:
                raise ValueError("Locked evaluation requires exclusion provenance")
            verify_bundle(evidence_path, exclusions, manifest.get("layouts"))
        return original(manifest, registry, evidence, exclusions)
    return validate


def main():
    from . import context_runtime, openvla_bridge

    argv = sys.argv[1:]
    if "--help" in argv or "-h" in argv:
        print("Locked evaluations also require --exclusion-evidence <bundle.json>.", file=sys.stderr)
        openvla_bridge.main()
        return
    args, cleaned = parse_launch(argv)
    original_argv = sys.argv[:]
    original = context_runtime.validate_manifest
    context_runtime.validate_manifest = guarded_validator(original, args.exclusion_evidence)
    try:
        sys.argv = [sys.argv[0], *cleaned]
        openvla_bridge.main()
    finally:
        context_runtime.validate_manifest = original
        sys.argv = original_argv


if __name__ == "__main__":
    main()
