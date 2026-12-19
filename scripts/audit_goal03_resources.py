"""Read-only Goal 03 server snapshot. Paths and host names are never written to the result."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess


def sha(data):
    return hashlib.sha256(data).hexdigest()


def budget(own, peer, reserved, required):
    if min(own, peer, reserved, required) < 0:
        raise ValueError("Negative size")
    limit = 20 * 1024 ** 3
    return {"limit_bytes": limit, "reservation_assumption_bytes": reserved,
            "headroom_after_reservation_bytes": limit - own - peer - reserved,
            "fresh_checkpoint_bytes": required,
            "additional_quota_for_fresh_checkpoint_bytes": max(0, own + peer + reserved + required - limit)}


REMOTE = r'''
import base64,hashlib,json,os,shutil,subprocess
from pathlib import Path
from datetime import datetime,timezone
payload=json.loads(base64.b64decode("PAYLOAD"))
own=Path(payload["project"]).resolve(strict=True)
parent=Path(payload["peer_parent"]).resolve(strict=True)
peers=[p.resolve() for p in parent.iterdir() if p.is_dir() and not p.is_symlink() and "residual" in p.name.lower()]
if len(peers)!=1: raise ValueError("Ambiguous peer root")
peer=peers[0]
if own==peer or own in peer.parents or peer in own.parents: raise ValueError("Overlapping roots")
def du(p):return int(subprocess.check_output(["du","-sb",str(p)],text=True).split()[0])
scope={"__name__":"inventory_audit"}
exec(compile(base64.b64decode(payload["inventory"]),"checkpoint_inventory","exec"),scope)
inventory=scope["scan"](own,payload["files"])
def rows(args):
 return [line.split(",") for line in subprocess.check_output(["nvidia-smi"]+args+["--format=csv,noheader,nounits"],text=True).splitlines() if line.strip()]
gpus=rows(["--query-gpu=index,uuid,name,pci.bus_id,memory.used,memory.total,utilization.gpu"])
apps=rows(["--query-compute-apps=gpu_uuid,pid"])
def digest(s):return hashlib.sha256(s.strip().encode()).hexdigest()
gpu=[]
for row in gpus:
 index,uuid,name,pci,used,total,util=[v.strip() for v in row]
 gpu.append(dict(index=int(index),uuid_sha256=digest(uuid),pci_sha256=digest(pci),name=name,
                 used_mib=int(used),total_mib=int(total),utilization_pct=int(util),
                 compute_process_count=sum(a[0].strip()==uuid for a in apps)))
print(json.dumps(dict(observed_utc=datetime.now(timezone.utc).isoformat(),own_bytes=du(own),
    peer_bytes=du(peer),filesystem_free_bytes=shutil.disk_usage(own).free,inventory=inventory,gpus=gpu)))
'''


def main():
    p = argparse.ArgumentParser()
    for name in ("host", "project-root", "peer-parent", "lock", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--reserved-bytes", required=True, type=int)
    a = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", a.host) or a.host.startswith("-"):
        raise ValueError("Invalid SSH host alias")
    output = Path(a.output)
    if output.exists():
        raise FileExistsError(output)
    lock_bytes = Path(a.lock).read_bytes()
    lock = json.loads(lock_bytes)
    inventory = Path(__file__).resolve().parents[1] / "src/acaa_goal03/checkpoint_inventory.py"
    payload = {"project": a.project_root, "peer_parent": a.peer_parent, "files": lock["files"],
               "inventory": base64.b64encode(inventory.read_bytes()).decode()}
    encoded = base64.b64encode(json.dumps(payload).encode()).decode()
    remote = REMOTE.replace("PAYLOAD", encoded)
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ForwardAgent=no", "-o", "ConnectTimeout=10",
               a.host, "base64 -d -i | python3 -B"]
    proc = subprocess.run(command, input=base64.b64encode(remote.encode()), stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, timeout=300)
    if proc.returncode:
        raise RuntimeError("Read-only remote audit failed with exit code " + str(proc.returncode))
    result = json.loads(proc.stdout)
    result["model_revision"] = lock["revision"]
    result["model_lock_sha256"] = sha(lock_bytes)
    result["budget"] = budget(result["own_bytes"], result["peer_bytes"], a.reserved_bytes,
                              sum(f["bytes"] for f in lock["files"]))
    result["reservation_note"] = "Historical reservation assumption; confirm before deployment."
    result["gpu_note"] = "Snapshot only. No GPU selected or allocated and EGL mapping not checked."
    with output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({"budget": result["budget"], "filesystem_free_bytes": result["filesystem_free_bytes"],
                      "matched_large_files": len(result["inventory"]["matches"]),
                      "inventory_errors": result["inventory"]["errors"]}))


if __name__ == "__main__":
    main()
