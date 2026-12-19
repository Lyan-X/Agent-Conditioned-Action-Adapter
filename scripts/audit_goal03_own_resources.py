"""Read-only own-project inventory and conservative capacity bound.

The peer project is deliberately outside this audit's scope.
"""
import argparse
import base64
import hashlib
import json
import re
from pathlib import Path, PurePosixPath
import subprocess

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "src/acaa_goal03/checkpoint_inventory.py"
LOCK = ROOT / "research/goal03_language/openvla_model_lock.json"
LIMIT = 20 * 1024 ** 3


def bound(snapshot, required, reserved):
    own, free = snapshot["own_bytes"], snapshot["filesystem_free_bytes"]
    if min(own, free, required, reserved) < 0:
        raise ValueError("Negative capacity")
    return {
        "limit_bytes": LIMIT, "reservation_assumption_bytes": reserved,
        "own_bytes": own, "filesystem_free_bytes": free,
        "fresh_checkpoint_bytes": required,
        "maximum_headroom_if_peer_zero_bytes": max(0, LIMIT - own - reserved),
        "minimum_additional_quota_if_peer_zero_bytes": max(0, own + reserved + required - LIMIT),
        "minimum_physical_shortfall_for_fresh_checkpoint_bytes": max(0, required - free),
    }


def live_snapshot(host, project_root, files):
    if not re.fullmatch(r"[A-Za-z0-9._-]+", host) or host.startswith("-"):
        raise ValueError("Invalid SSH host alias")
    root = PurePosixPath(project_root)
    if not root.is_absolute() or str(root) == "/" or ".." in root.parts:
        raise ValueError("An explicitly authorized absolute project root is required")
    payload = base64.b64encode(json.dumps({
        "own": str(root), "files": files,
        "inventory": base64.b64encode(INVENTORY.read_bytes()).decode(),
    }).encode()).decode()
    remote = r"""
import base64,json,pathlib,subprocess,shutil,datetime
p=json.loads(base64.b64decode('PAYLOAD'))
own=pathlib.Path(p['own']).resolve(strict=True)
scope={'__name__':'inventory_audit'}
exec(compile(base64.b64decode(p['inventory']),'checkpoint_inventory','exec'),scope)
inventory=scope['scan'](own,p['files'])
print(json.dumps({'observed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'own_bytes':int(subprocess.check_output(['du','-sb',str(own)],text=True).split()[0]),
 'filesystem_free_bytes':shutil.disk_usage(own).free,'inventory':inventory,
 'scope':'own authorized project only; no peer access, GPU or writes'}))
""".replace("PAYLOAD", payload)
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ForwardAgent=no", "-o", "ConnectTimeout=10",
         host, "base64 -d -i | python3 -B"],
        input=base64.b64encode(remote.encode()), capture_output=True, timeout=300, check=True)
    return json.loads(proc.stdout)


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--snapshot", help="Previously captured path-free JSON")
    source.add_argument("--project-root", help="Authorized own server project only")
    parser.add_argument("--host", help="Authorized SSH alias for a live own-project audit")
    parser.add_argument("--reserved-bytes", required=True, type=int)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if bool(args.project_root) != bool(args.host):
        parser.error("--host and --project-root must be supplied together")
    lock_bytes = LOCK.read_bytes()
    lock = json.loads(lock_bytes)
    snapshot = (json.loads(Path(args.snapshot).read_text(encoding="utf-8")) if args.snapshot
                else live_snapshot(args.host, args.project_root, lock["files"]))
    result = {
        "observed_utc": snapshot["observed_utc"], "scope": "Own project only; peer usage unknown.",
        "lock_sha256": hashlib.sha256(lock_bytes).hexdigest(),
        "model_revision": lock["revision"], "inventory": snapshot["inventory"],
        "bound": bound(snapshot, sum(f["bytes"] for f in lock["files"]), args.reserved_bytes),
        "limitations": "Fresh checkpoint only. No environment, output or peer growth included. "
                       "No GPU selection or allocation. Inventory is restricted to the own project.",
    }
    with Path(args.output).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
