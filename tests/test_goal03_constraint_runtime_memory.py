import sys
import types
import unittest

from acaa_goal03.constraint_runtime_memory import memory_instantiator, TemplateFinder


class MemoryTemplateTests(unittest.TestCase):
    def test_compiles_exact_template_without_file(self):
        module = types.SimpleNamespace(_FILE_PREFIX="goal03_test_",
            get_remote_module_template=lambda flag: "value = {value!r}")
        fn = memory_instantiator(module)
        name = "goal03_test_non_scriptable"
        try:
            generated = fn(name, {"value": 17}, True)
            self.assertEqual(generated.value, 17)
            self.assertIs(fn(name, {"value": 17}, True), generated)
            with self.assertRaises(RuntimeError):
                fn(name, {"value": 18}, True)
        finally:
            sys.modules.pop(name, None)

    def test_scripted_and_failed_templates_are_rejected(self):
        module = types.SimpleNamespace(_FILE_PREFIX="goal03_test_",
            get_remote_module_template=lambda flag: "raise ValueError('invalid')")
        fn = memory_instantiator(module)
        with self.assertRaises(RuntimeError):
            fn("scripted", {}, True)
        with self.assertRaises(ValueError):
            fn("goal03_test_non_scriptable", {}, True)
        self.assertNotIn("goal03_test_non_scriptable", sys.modules)

    def test_other_imports_are_untouched(self):
        self.assertIsNone(TemplateFinder().find_spec("unrelated", []))
