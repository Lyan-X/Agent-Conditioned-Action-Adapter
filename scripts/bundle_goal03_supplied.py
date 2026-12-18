"""Bundle the diagnostic modules for an in-memory, offline remote invocation."""
import argparse
import base64
from pathlib import Path


def bundle(root, version=1):
    names = ("benchmark", "fast_rua", "supplied_s2") + {1: (), 2: ("supplied_s2_v2",), 3: ("plain_s2",)}[version]
    lines = ["import sys, types", "sys.dont_write_bytecode = True",
             "package = types.ModuleType('acaa_goal03')", "package.__path__ = []",
             "sys.modules['acaa_goal03'] = package"]
    for name in names:
        source = (root / "src" / "acaa_goal03" / (name + ".py")).read_text(encoding="utf-8-sig")
        encoded = base64.b64encode(source.encode()).decode()
        full = "acaa_goal03." + name
        lines.extend(["module = types.ModuleType(" + repr(full) + ")",
                      "module.__package__ = 'acaa_goal03'",
                      "sys.modules[" + repr(full) + "] = module",
                      "exec(__import__('base64').b64decode(" + repr(encoded) + "), module.__dict__)",
                      "setattr(package, " + repr(name) + ", module)"])
    lines.append("module.main()")
    return base64.b64encode(("\n".join(lines) + "\n").encode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--version", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    with Path(args.output).open("xb") as out:
        out.write(bundle(root, args.version) + b"\n")


if __name__ == "__main__":
    main()
