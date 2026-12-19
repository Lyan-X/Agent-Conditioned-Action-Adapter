"""Avoid an unused distributed-JIT temporary directory in read-only inference."""
import os
import sys
import tempfile

TARGET = "torch.distributed.nn.jit.instantiator"
DISABLED_PATH = "/__goal03_distributed_jit_disabled__"


def install():
    original = tempfile.TemporaryDirectory

    class ReadOnlyTemporaryDirectory(original):
        def __init__(self, *args, **kwargs):
            caller = sys._getframe(1).f_globals.get("__name__")
            self._goal03_disabled = caller == TARGET
            if self._goal03_disabled:
                if os.path.lexists(DISABLED_PATH):
                    raise RuntimeError("Reserved disabled path unexpectedly exists")
                self.name = DISABLED_PATH
            else:
                super().__init__(*args, **kwargs)

        def cleanup(self):
            if not self._goal03_disabled:
                return super().cleanup()

    tempfile.TemporaryDirectory = ReadOnlyTemporaryDirectory
    return original


def main():
    from . import context_constraint_s2
    install()
    context_constraint_s2.main()
