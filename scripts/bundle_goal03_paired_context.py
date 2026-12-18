"""Bundle frozen code and audited development images for in-memory SSH execution."""
import argparse
import base64
import json
from pathlib import Path

from acaa_goal03.paired_context_common import SEEDS, SKILLS, load_protocol, sha

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("benchmark", "fast_rua", "openvla_bridge", "skill_contexts",
           "paired_context_common", "paired_context_s2")


def bundle(capture):
    load_protocol(ROOT)
    manifest = (capture / "capture.jsonl").read_bytes()
    rows = [json.loads(line) for line in manifest.decode("utf-8").splitlines()]
    pairs = {(r["skill"], r["seed"]): r for r in rows[1:]}
    if len(pairs) != len(rows) - 1 or set(pairs) != {(s, n) for s in SKILLS for n in SEEDS}:
        raise ValueError("Incomplete capture")
    images = {}
    for key, row in pairs.items():
        if not row["pair_valid"]:
            raise ValueError("A pair failed capture validation")
        first, second = row["variants"]
        for field in ("restored_state_sha256", "stabilized_state_sha256", "rgb_sha256", "proprio_sha256"):
            if first[field] != second[field]:
                raise ValueError("Pair mismatch")
        expected = key[0] + "_" + str(key[1]) + "_v0.png"
        if first["image_file"] != expected:
            raise ValueError("Invalid image name")
        raw = (capture / expected).read_bytes()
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
    protocol_hash = sha((ROOT / "research/goal03_language/PAIRED_CONTEXT_PROTOCOL.json").read_bytes())
    lines.extend(["module.CAPTURE_DATA = " + repr(images), "module.PROTOCOL_SHA256 = " + repr(protocol_hash),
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
