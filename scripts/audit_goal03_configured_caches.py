"""Check only configured caches for the two locked public checkpoints."""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess

REMOTE = r'''
import base64,json,os
from datetime import datetime,timezone
from pathlib import Path
locks=json.loads(base64.b64decode("PAYLOAD"))
def check(root, names):
    matches=0
    for name,size in names:
        p=root/name
        try:
            matches += p.is_file() and p.stat().st_size==size and os.access(p,os.R_OK)
        except OSError:
            pass
    return {"directory_exists":root.is_dir(),"matching_size_files":matches,
            "required_files":len(names),"all_size_matches":matches==len(names)}
hf=[Path.home()/".cache/huggingface/hub"]
for k in ("HF_HUB_CACHE","HUGGINGFACE_HUB_CACHE","TRANSFORMERS_CACHE"):
    if os.environ.get(k):hf.append(Path(os.environ[k]).expanduser())
if os.environ.get("HF_HOME"):hf.append(Path(os.environ["HF_HOME"]).expanduser()/"hub")
hf=list(dict.fromkeys(str(x.resolve()) for x in hf))
oft=locks["oft"]
hf_results=[]
for root in hf:
    snapshot=Path(root)/"models--moojink--openvla-7b-oft-finetuned-libero-spatial-object-goal-10"/"snapshots"/oft["revision"]
    hf_results.append(check(snapshot,[(x["name"],x["bytes"]) for x in oft["files"]]))
openpi=Path(os.environ.get("OPENPI_DATA_HOME","~/.cache/openpi")).expanduser()/"openpi-assets"
pi_results=check(openpi,[(x["name"],int(x["size"])) for x in locks["pi"]["objects"]])
print(json.dumps({"observed_utc":datetime.now(timezone.utc).isoformat(),
    "oft_configured_cache_count":len(hf),"oft_snapshots":hf_results,"openpi_cache":pi_results}))
'''


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def validate(locks):
    if not re.fullmatch(r"[0-9a-f]{40}", locks["oft"]["revision"]):
        raise ValueError("Invalid revision")
    for group, key, prefix in (("oft", "files", ""), ("pi", "objects", "checkpoints/pi05_libero/")):
        items = locks[group][key]
        if not items:
            raise ValueError("Empty lock")
        seen = set()
        for item in items:
            name = item["name"]
            path = PurePosixPath(name)
            size = int(item["bytes"] if group == "oft" else item["size"])
            if (not name or path.is_absolute() or ".." in path.parts or
                    not name.startswith(prefix) or name in seen or size < 0):
                raise ValueError("Invalid checkpoint object")
            seen.add(name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "oft-lock", "openpi-lock", "output"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", a.host):
        p.error("Invalid SSH host alias")
    output = Path(a.output)
    if output.exists():
        raise FileExistsError(output)
    raw_oft, raw_pi = Path(a.oft_lock).read_bytes(), Path(a.openpi_lock).read_bytes()
    locks = {"oft": json.loads(raw_oft), "pi": json.loads(raw_pi)}
    validate(locks)
    payload = base64.b64encode(json.dumps(locks).encode()).decode()
    code = REMOTE.replace("PAYLOAD", payload)
    proc = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ForwardAgent=no",
        "-o", "ConnectTimeout=10", a.host, "python3 -B -"], input=code.encode(),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60, check=True)
    result = json.loads(proc.stdout)
    result.update(scope="configured_public_checkpoint_caches_metadata_only",
                  oft_lock_sha256=sha(raw_oft), openpi_lock_sha256=sha(raw_pi),
                  oft_lock_sha256_lf=sha(raw_oft.replace(b"\r\n", b"\n")),
                  source_sha256_lf=sha(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
                  openpi_cache_rule_source="https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/shared/download.py",
                  note="Size matches require full integrity verification before use. No downloads or writes were requested on the server.")
    with output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
