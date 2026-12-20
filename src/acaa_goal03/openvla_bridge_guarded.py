"""Goal 03 entry point with the current storage authorization.

The original bridge remains unchanged because historical protocols hash it.
For pretrained evaluations use verified_openvla_readonly, which also
installs the read-only checkpoint loader. The bridge calls check_storage
before writing.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from . import openvla_bridge as bridge

GIB = 1024 ** 3
PROJECT_LIMIT = 50 * GIB
MIN_SHARED_FREE = 50 * GIB


def assess(project_bytes, peer_bytes, free_bytes, reserved_bytes, projected_bytes):
    values = (project_bytes, peer_bytes, free_bytes, reserved_bytes, projected_bytes)
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError("Resource counts must be nonnegative integers")
    used = project_bytes + peer_bytes
    return {
        "project_bytes": project_bytes,
        "peer_bytes": peer_bytes,
        "filesystem_free_bytes": free_bytes,
        "reserved_bytes": reserved_bytes,
        "projected_bytes": projected_bytes,
        "project_limit_bytes": PROJECT_LIMIT,
        "minimum_shared_free_bytes": MIN_SHARED_FREE,
        "budget_ok": used + reserved_bytes + projected_bytes <= PROJECT_LIMIT,
        "shared_reserve_ok": free_bytes - reserved_bytes - projected_bytes >= MIN_SHARED_FREE,
    }


def check_storage(project, peer, reserved_bytes, projected_bytes):
    roots = [Path(p).resolve(strict=True) for p in (project, peer)]
    value = os.environ.get("ACAA_PERSONAL_ROOT")
    if not value:
        raise ValueError("Set the authorized personal root in ACAA_PERSONAL_ROOT")
    personal = Path(value).resolve(strict=True)
    if Path("/data").resolve(strict=True) not in personal.parents:
        raise ValueError("Personal root must be below /data")
    if any(not p.is_dir() or personal not in p.parents for p in roots):
        raise ValueError("Both projects must be inside the authorized personal directory")
    if roots[0] == roots[1] or any(a in b.parents for a, b in
                                   ((roots[0], roots[1]), (roots[1], roots[0]))):
        raise ValueError("Project roots must be distinct and non-overlapping")
    data_device = Path("/data").stat().st_dev
    if any(p.stat().st_dev != data_device for p in roots):
        raise ValueError("Projects must reside on the shared /data filesystem")
    sizes = [int(subprocess.check_output(["du", "-sb", "--", str(p)], text=True).split()[0])
             for p in roots]
    result = assess(*sizes, shutil.disk_usage("/data").free, reserved_bytes, projected_bytes)
    if not result["budget_ok"] or not result["shared_reserve_ok"]:
        raise RuntimeError("Storage authorization or shared free-space reserve would be exceeded")
    return result


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--gpu-index", type=int, required=True)
    parser.add_argument("--egl-index", type=int, required=True)
    parser.add_argument("--reserved-uuid", action="append", default=[])
    args, _ = parser.parse_known_args()
    if "--execute" not in sys.argv[1:]:
        parser.error("A new run requires --execute")
    # Check the selected GPU before the legacy bridge creates an overlay.
    bridge.preflight_gpu(args.gpu_index, args.egl_index, args.reserved_uuid)
    bridge.check_storage = check_storage
    bridge.main()


if __name__ == "__main__":
    main()
