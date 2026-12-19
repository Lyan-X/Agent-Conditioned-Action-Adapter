"""Keep PyTorch's generated RPC Python modules in memory during inference."""
import contextlib
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import linecache
import os
import tempfile

TARGET = "torch.distributed.nn.jit.instantiator"
SENTINEL = "/proc/self/fd/-1/acaa-rpc-memory"


class _NoDirectory:
    name = SENTINEL

    def cleanup(self):
        pass


class _OriginalLoader:
    def __init__(self, loader, owner):
        self.loader, self.owner = loader, owner

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        original = tempfile.TemporaryDirectory
        tempfile.TemporaryDirectory = lambda *a, **k: _NoDirectory()
        try:
            self.loader.exec_module(module)
        finally:
            tempfile.TemporaryDirectory = original
        if not hasattr(module, "_write") or module.INSTANTIATED_TEMPLATE_DIR_PATH != SENTINEL:
            raise RuntimeError("Unexpected PyTorch RPC implementation")
        module._write = self.owner.store


class _MemoryRPC(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self):
        self.sources = {}

    def store(self, path, source):
        name, ext = os.path.splitext(os.path.basename(path))
        if os.path.dirname(path) != SENTINEL or ext != ".py" or not name.startswith("_remote_module_"):
            raise RuntimeError("Unexpected generated RPC module")
        self.sources[name] = source

    def find_spec(self, fullname, path=None, target=None):
        if fullname == TARGET:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is None or spec.loader is None:
                raise RuntimeError("PyTorch RPC loader unavailable")
            spec.loader = _OriginalLoader(spec.loader, self)
            return spec
        if fullname in self.sources:
            return importlib.util.spec_from_loader(fullname, self, origin="<memory-rpc>")
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        source = self.sources[module.__name__]
        filename = "<memory-rpc/" + module.__name__ + ".py>"
        module.__file__ = filename
        linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
        exec(compile(source, filename, "exec"), module.__dict__)

    def hashes(self):
        return {name: hashlib.sha256(src.encode()).hexdigest() for name, src in self.sources.items()}


@contextlib.contextmanager
def memory_rpc():
    import sys
    if TARGET in sys.modules:
        raise RuntimeError("PyTorch RPC already initialized")
    finder = _MemoryRPC()
    sys.meta_path.insert(0, finder)
    try:
        yield finder
    finally:
        sys.meta_path.remove(finder)
