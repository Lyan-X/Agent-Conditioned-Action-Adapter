"""Bundle the diagnostic modules for an in-memory, offline remote invocation."""
import argparse
import base64
from pathlib import Path


def bundle(root):
    names = ("benchmark", "fast_rua", "supplied_s2")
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
                      "exec(__import__('base64').b64decode(" + repr(encoded) + "), module.__dict__)"])
    lines.append("module.main()")
    return base64.b64encode(("\n".join(lines) + "\n").encode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    with Path(args.output).open("xb") as out:
        out.write(bundle(root) + b"\n")


if __name__ == "__main__":
    main()
