"""Build a memory-only bundle for the preregistered factorial S2 study."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("benchmark", "fast_rua", "openvla_bridge", "factorial_s2")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bundle():
    protocol_path = ROOT / "research/goal03_language/FACTORIAL_S2_PROTOCOL.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    for name, expected in protocol["source_sha256_lf"].items():
        path = (ROOT / name).resolve()
        if ROOT not in path.parents or sha(path.read_text(encoding="utf-8-sig").encode()) != expected:
            raise ValueError("Locked source changed: " + name)
    capture = ROOT / "research/goal03_language/figures/paired_context_capture_001"
    manifest = [json.loads(line) for line in (capture / "capture.jsonl").read_text(encoding="utf-8").splitlines()]
    records = {(r["skill"], r["seed"]): r for r in manifest[1:]}
    images = {}
    for seed in protocol["seeds"]:
        record = records["pick", seed]
        first, second = record["variants"]
        if not record["pair_valid"] or first["rgb_sha256"] != second["rgb_sha256"]:
            raise ValueError("Unpaired capture")
        name = "pick_" + str(seed) + "_v0.png"
        if first["image_file"] != name:
            raise ValueError("Unexpected image filename")
        raw = (capture / name).read_bytes()
        if sha(raw) != first["image_sha256"] or sha(raw) != protocol["image_sha256"][str(seed)]:
            raise ValueError("Image differs from lock")
        images[str(seed)] = {"png": base64.b64encode(raw).decode(), "sha256": sha(raw)}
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
    lines.extend(["module.CAPTURE_DATA = " + repr(images), "module.PROTOCOL_DATA = " + repr(protocol),
                  "module.PROTOCOL_SHA256 = " + repr(sha(protocol_path.read_bytes())),
                  "module.main()"])
    return base64.b64encode(("\n".join(lines) + "\n").encode()) + b"\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with Path(args.output).open("xb") as out:
        out.write(bundle())


if __name__ == "__main__":
    main()
