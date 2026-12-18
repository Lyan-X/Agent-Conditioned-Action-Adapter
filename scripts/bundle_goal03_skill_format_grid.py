"""Bundle the fixed-image S2 remapping pilot for in-memory SSH execution."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

MODULES = ("benchmark", "fast_rua", "openvla_bridge", "skill_contexts", "skill_s2_id_grid", "skill_s2_format_grid")


def bundle(root):
    capture = root / "research/goal03_language/figures/cross_skill_capture_001"
    manifest = json.loads((capture / "capture.json").read_text(encoding="utf-8"))
    images = {}
    for record in manifest["records"]:
        skill = record["skill"]
        if skill not in ("pick", "drawer", "push") or record["file"] != skill + ".png":
            raise ValueError("Unexpected image")
        data = (capture / record["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != record["image_sha256"]:
            raise ValueError("Image hash mismatch")
        images[skill] = {"png": base64.b64encode(data).decode(), "sha256": record["image_sha256"]}
    if set(images) != {"pick", "drawer", "push"}:
        raise ValueError("Incomplete capture")
    lines = ["import sys, types", "sys.dont_write_bytecode = True",
             "package = types.ModuleType('acaa_goal03')", "package.__path__ = []",
             "sys.modules['acaa_goal03'] = package"]
    for name in MODULES:
        source = (root / "src/acaa_goal03" / (name + ".py")).read_text(encoding="utf-8-sig")
        encoded = base64.b64encode(source.encode()).decode()
        full = "acaa_goal03." + name
        lines.extend(["module = types.ModuleType(" + repr(full) + ")",
                      "module.__package__ = 'acaa_goal03'",
                      "sys.modules[" + repr(full) + "] = module",
                      "exec(__import__('base64').b64decode(" + repr(encoded) + "), module.__dict__)",
                      "setattr(package, " + repr(name) + ", module)"])
    lines.extend(["module.CAPTURE_DATA = " + repr(images), "module.main()"])
    return base64.b64encode(("\n".join(lines) + "\n").encode()) + b"\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    a = p.parse_args()
    with Path(a.output).open("xb") as out:
        out.write(bundle(Path(__file__).resolve().parents[1]))


if __name__ == "__main__":
    main()
