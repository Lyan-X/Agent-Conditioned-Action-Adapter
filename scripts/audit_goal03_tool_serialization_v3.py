"""Read-only processor audit with in-memory PyTorch import compatibility."""
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
base = runpy.run_path(str(ROOT / "scripts/audit_goal03_tool_serialization_v2.py"))
main = base["main"]
state = main.__globals__
worker = state["WORKER"]
shim = (ROOT / "src/acaa_goal03/constraint_runtime_shim.py").read_text(encoding="utf8")
memory = (ROOT / "src/acaa_goal03/constraint_runtime_memory.py").read_text(encoding="utf8")
prefix = """
import os, sys, types, tempfile
sentinel = "/__goal03_readonly_temp_disabled__"
if os.path.lexists(sentinel):
    raise RuntimeError("Reserved temporary path exists")
tempfile.tempdir = sentinel
package = types.ModuleType("acaa_goal03")
package.__path__ = []
sys.modules["acaa_goal03"] = package
"""
for name, source in (("constraint_runtime_shim", shim), ("constraint_runtime_memory", memory)):
    full = "acaa_goal03." + name
    prefix += (
        "module = types.ModuleType(" + repr(full) + ")\n"
        "module.__package__ = 'acaa_goal03'\n"
        "sys.modules[" + repr(full) + "] = module\n"
        "exec(compile(" + repr(source) + ", " + repr("<" + name + ">") + ", 'exec'), module.__dict__)\n"
        "setattr(package, " + repr(name) + ", module)\n"
    )
prefix += "package.constraint_runtime_memory.install()\n"
changes = (
    ("try:\n    data = json.load(sys.stdin)", "stage = 'input'\ntry:\n    data = json.load(sys.stdin)"),
    ("        from transformers import AutoProcessor", "        stage = 'processor_import'\n        from transformers import AutoProcessor"),
    ("        processor = AutoProcessor.from_pretrained", "        stage = 'processor_load'\n        processor = AutoProcessor.from_pretrained"),
    ("                rendered = processor.apply_chat_template", "                stage = 'template_render'\n                rendered = processor.apply_chat_template"),
    ("                tokens = processor.apply_chat_template", "                stage = 'template_tokenize'\n                tokens = processor.apply_chat_template"),
    ('    print(json.dumps({"status": "error", "error_type": type(exc).__name__}))',
     '''    import traceback
    frames = [{"file": os.path.basename(f.filename), "function": f.name, "line": f.lineno}
              for f in traceback.extract_tb(exc.__traceback__)[-6:]]
    print(json.dumps({"status": "error", "error_type": type(exc).__name__, "stage": stage, "frames": frames}))'''),
)
for before, after in changes:
    if worker.count(before) != 1:
        raise RuntimeError("Unexpected worker source")
    worker = worker.replace(before, after)
state["WORKER"] = prefix + worker
state["PROTOCOL"] = ROOT / "research/goal03_language/TOOL_SERIALIZATION_PROTOCOL_003.json"

if __name__ == "__main__":
    main()
