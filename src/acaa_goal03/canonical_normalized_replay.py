"""Replay the preferred-grammar language with the existing syntax control."""
import argparse
import hashlib
from pathlib import Path
import sys

from . import context_runtime, verified_development_openvla
from .standard_language_normalization import normalize

S2_SHA256 = "0fef08a04ffbf0c0dbdfcf573c2073454798ed80c4356eba32b2f4f0feeb28c6"


def checked_source(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != S2_SHA256:
        raise ValueError("Unexpected canonical generation stream")


def main():
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--s2-records", required=True)
    p.add_argument("--arm", choices=("G+",), required=True)
    args, _ = p.parse_known_args()
    checked_source(args.s2_records)
    original = context_runtime.generation_index

    def generation_index(*values, **kwargs):
        return normalize(original(*values, **kwargs))

    try:
        context_runtime.generation_index = generation_index
        return verified_development_openvla.main()
    finally:
        context_runtime.generation_index = original


if __name__ == "__main__":
    main()
