"""Bundle the cross-skill S2 diagnostic for in-memory SSH execution."""
import argparse
import base64
from pathlib import Path

MODULES = ("benchmark", "fast_rua", "openvla_bridge", "skill_contexts", "skill_s2")


def bundle(root):
    lines = ["import sys, types", "sys.dont_write_bytecode = True",
             "package = types.ModuleType('acaa_goal03')", "package.__path__ = []",
             "sys.modules['acaa_goal03'] = package"]
    for name in MODULES:
        source = (root / "src" / "acaa_goal03" / (name + ".py")).read_text(encoding="utf-8-sig")
        encoded = base64.b64encode(source.encode()).decode()
        full = "acaa_goal03." + name
        lines.extend(["module = types.ModuleType(" + repr(full) + ")",
                      "module.__package__ = 'acaa_goal03'",
                      "sys.modules[" + repr(full) + "] = module",
                      "exec(__import__('base64').b64decode(" + repr(encoded) + "), module.__dict__)",
                      "setattr(package, " + repr(name) + ", module)"])
    lines.append("module.main()")
    return base64.b64encode(("\n".join(lines) + "\n").encode()) + b"\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    with Path(a.output).open("xb") as out:
        out.write(bundle(root))


if __name__ == "__main__":
    main()
