"""Load PyTorch's unused distributed template in memory under the write guard."""
import hashlib
import importlib.abc
import importlib.machinery
import os
import sys
import types

from . import constraint_runtime_shim

TARGET = "torch.distributed.nn.jit.instantiator"


def memory_instantiator(module):
    def instantiate(name, fields, move_to_cuda):
        if name != module._FILE_PREFIX + "non_scriptable" or move_to_cuda is not True:
            raise RuntimeError("Distributed scripted templates are disabled")
        code = module.get_remote_module_template(move_to_cuda).format(**fields)
        digest = hashlib.sha256(code.encode()).hexdigest()
        existing = sys.modules.get(name)
        if existing is not None:
            if getattr(existing, "_goal03_template_sha256", None) != digest:
                raise RuntimeError("Conflicting generated module")
            return existing
        generated = types.ModuleType(name)
        generated.__file__ = "<goal03 in-memory PyTorch template>"
        generated._goal03_template_sha256 = digest
        sys.modules[name] = generated
        try:
            exec(compile(code, generated.__file__, "exec"), generated.__dict__)
        except BaseException:
            sys.modules.pop(name, None)
            raise
        return generated
    return instantiate


class TemplateLoader:
    def __init__(self, delegate):
        self.delegate = delegate

    def create_module(self, spec):
        return self.delegate.create_module(spec)

    def exec_module(self, module):
        self.delegate.exec_module(module)
        module._do_instantiate_remote_module_template = memory_instantiator(module)


class TemplateFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            raise ImportError("PyTorch template loader unavailable")
        spec.loader = TemplateLoader(spec.loader)
        return spec


def install():
    if TARGET in sys.modules:
        raise RuntimeError("PyTorch template module already imported")
    constraint_runtime_shim.install()
    sys.meta_path.insert(0, TemplateFinder())


def main():
    install()
    if sys.argv[1:] == ["--import-check"]:
        os.environ.update(CUDA_VISIBLE_DEVICES="", CUDA_CACHE_DISABLE="1",
                          HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        sys.dont_write_bytecode = True
        from .context_constraint_s2 import deny_python_writes
        sys.addaudithook(deny_python_writes)
        import torch
        import torch.distributed.fsdp
        module = sys.modules[TARGET]
        if not getattr(module._do_instantiate_remote_module_template, "__closure__", None):
            raise RuntimeError("In-memory template loader not installed")
        print("PyTorch read-only import check passed", torch.__version__, flush=True)
        return
    from . import context_constraint_s2
    context_constraint_s2.main()
