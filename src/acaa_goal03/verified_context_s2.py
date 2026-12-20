"""Run the historical context S2 entry with the current storage guard.

The pinned context_s2 module stays unchanged. This wrapper is for new runs.
"""
from contextlib import contextmanager

from . import context_s2
from . import openvla_bridge_guarded as storage_guard


@contextmanager
def guarded_storage(module):
    original = module.check_storage
    module.check_storage = storage_guard.check_storage
    try:
        yield
    finally:
        module.check_storage = original


def main():
    with guarded_storage(context_s2):
        context_s2.main()


if __name__ == "__main__":
    main()