"""Bundle the matched control in memory after verifying its protocol and frames."""
import argparse
import base64
import json
from pathlib import Path

from acaa_goal03.paired_context_common import SEEDS, SKILLS, load_protocol, sha

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("benchmark", "fast_rua", "openvla_bridge", "skill_contexts",
           "paired_context_common", "paired_context_s2", "paired_context_s2_sufficient")


def bundle(capture):
    load_protocol(ROOT)
    protocol = ROOT / "research/goal03_language/SUFFICIENT_CONTEXT_PROTOCOL.json"
    doc = json.loads(protocol.read_text(encoding="utf-8"))
    for name, digest in doc["sha256_lf"].items():
        if sha((ROOT / name).read_text(encoding="utf-8-sig").encode()) != digest:
            raise ValueError("Frozen source changed: " + name)
    manifest = (capture / "capture.jsonl").read_bytes()
    if sha(manifest) != doc["capture_sha256"]:
        raise ValueError("Capture manifest changed")
    rows = [json.loads(x) for x in manifest.decode("utf-8").splitlines()][1:]
    pairs = {(r["skill"], r["seed"]): r for r in rows}
    if len(pairs) != len(rows) or set(pairs) != {(s, n) for s in SKILLS for n in SEEDS}:
        raise ValueError("Incomplete capture")
    images = {}
    for key, row in pairs.items():
        if not row["pair_valid"]:
            raise ValueError("Invalid capture pair")
        name = key[0] + "_" + str(key[1]) + "_v0.png"
        first, second = row["variants"]
        if first["image_file"] != name or first["rgb_sha256"] != second["rgb_sha256"]:
            raise ValueError("Invalid paired frame")
        raw = (capture / name).read_bytes()
        if sha(raw) != first["image_sha256"]:
            raise ValueError("Image hash mismatch")
        images[key] = {"png": base64.b64encode(raw).decode("ascii"), "image_sha256": sha(raw)}
    lines = ["import sys, types", "sys.dont_write_bytecode = True",
             "package = types.ModuleType('acaa_goal03')", "package.__path__ = []",
             "sys.modules['acaa_goal03'] = package"]
    for name in MODULES:
        source = (ROOT / "src/acaa_goal03" / (name + ".py")).read_text(encoding="utf-8-sig")
        encoded = base64.b64encode(source.encode()).decode()
        full = "acaa_goal03." + name
        lines.extend(["module = types.ModuleType(" + repr(full) + ")",
                      "module.__package__ = 'acaa_goal03'",
                      "sys.modules[" + repr(full) + "] = module",
                      "exec(__import__('base64').b64decode(" + repr(encoded) + "), module.__dict__)",
                      "setattr(package, " + repr(name) + ", module)"])
    lines.extend(["module.CAPTURE_DATA = " + repr(images), "module.PROTOCOL_SHA256 = " + repr(sha(protocol.read_bytes())),
                  "module.main()"])
    return base64.b64encode(("\n".join(lines) + "\n").encode()) + b"\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--capture", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    with Path(a.output).open("xb") as out:
        out.write(bundle(Path(a.capture).resolve()))


if __name__ == "__main__":
    main()
