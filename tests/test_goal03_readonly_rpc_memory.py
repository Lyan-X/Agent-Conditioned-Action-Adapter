import importlib
import sys
import types
import unittest
from unittest.mock import patch

from acaa_goal03.readonly_rpc_memory import SENTINEL, TARGET, memory_rpc


class ReadonlyRpcTests(unittest.TestCase):
    def test_generated_source_is_imported_from_memory(self):
        name = "_remote_module_acaa_test"
        try:
            with memory_rpc() as rpc:
                rpc.store(SENTINEL + "/" + name + ".py", "answer = 42\n")
                module = importlib.import_module(name)
                self.assertEqual(module.answer, 42)
                self.assertTrue(module.__file__.startswith("<memory-rpc/"))
                self.assertEqual(len(rpc.hashes()[name]), 64)
        finally:
            sys.modules.pop(name, None)

    def test_rejects_paths_outside_the_rpc_sentinel(self):
        with memory_rpc() as rpc:
            for path in ("/tmp/_remote_module_test.py", SENTINEL + "/other.py"):
                with self.assertRaisesRegex(RuntimeError, "Unexpected"):
                    rpc.store(path, "pass")

    def test_refuses_already_initialized_rpc(self):
        with patch.dict(sys.modules, {TARGET: types.ModuleType(TARGET)}):
            with self.assertRaisesRegex(RuntimeError, "already initialized"):
                with memory_rpc():
                    pass


if __name__ == "__main__":
    unittest.main()
