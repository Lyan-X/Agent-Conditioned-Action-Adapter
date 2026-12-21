"""Guarded entry points for standard Spatial language generation and replay."""
import argparse
import base64
import json
from pathlib import Path
import sys

from . import nvidia_egl, openvla_bridge as bridge, openvla_bridge_guarded as guard
from . import standard_replay, standard_s2_plus, verified_openvla_readonly as readonly
from .standard_language import validate_capture


def load_capture(directory):
    directory = Path(directory).resolve(strict=True)
    manifest = json.loads((directory / "capture.json").read_text(encoding="utf8"))
    validate_capture(manifest)
    images = {r["file"]: base64.b64encode((directory / r["file"]).read_bytes()).decode("ascii")
              for r in manifest["records"]}
    return {"manifest": manifest, "images": images}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("s2", "replay"):
        raise SystemExit("Usage: python -m acaa_goal03.standard_run {s2|replay} [options]")
    mode, argv = sys.argv[1], sys.argv[2:]
    module = standard_s2_plus if mode == "s2" else standard_replay
    if "--help" in argv or "-h" in argv:
        old = sys.argv
        try:
            sys.argv = [old[0], "--help"]
            module.main()
        finally:
            sys.argv = old
        return
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    if mode == "s2":
        parser.add_argument("--capture-dir", required=True)
    else:
        parser.add_argument("--overlay", required=True)
    args, remaining = parser.parse_known_args(argv)
    old_argv, old_importlib = sys.argv, standard_replay.importlib
    old_capture, old_storage = standard_s2_plus.CAPTURE_DATA, standard_s2_plus.check_storage
    try:
        if mode == "s2":
            standard_s2_plus.CAPTURE_DATA = load_capture(args.capture_dir)
            standard_s2_plus.check_storage = guard.check_storage
            forwarded = remaining
        else:
            forwarded = ["--overlay", args.overlay, *remaining]
        sys.argv = [old_argv[0], *forwarded]
        with nvidia_egl.nvidia_mapping(bridge), readonly.guarded_storage(bridge):
            if mode == "s2":
                module.main()
            else:
                with readonly.isolated_cache(args.overlay), readonly.readonly_bridge(bridge):
                    standard_replay.importlib = bridge.importlib
                    module.main()
    finally:
        sys.argv, standard_replay.importlib = old_argv, old_importlib
        standard_s2_plus.CAPTURE_DATA, standard_s2_plus.check_storage = old_capture, old_storage


if __name__ == "__main__":
    main()
