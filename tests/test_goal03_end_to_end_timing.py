import io
from types import SimpleNamespace
import unittest

from acaa_goal03.end_to_end_timing import read_wire
from acaa_goal03.timing_s2_worker import GIB, memory_limits


class TimingTests(unittest.TestCase):
    def test_memory_guard_preserves_headroom(self):
        self.assertEqual(memory_limits(7 * GIB, 32 * GIB), {0: 3 * GIB, "cpu": 16 * GIB})
        self.assertEqual(memory_limits(5 * GIB, 24 * GIB)[0], 3 * GIB)
        with self.assertRaises(RuntimeError):
            memory_limits(4 * GIB, 32 * GIB)
        with self.assertRaises(RuntimeError):
            memory_limits(7 * GIB, 16 * GIB)

    def test_worker_protocol_rejects_eof(self):
        self.assertEqual(read_wire(SimpleNamespace(stdout=io.StringIO('{"event":"ready"}\n'))), {"event": "ready"})
        with self.assertRaises(RuntimeError):
            read_wire(SimpleNamespace(stdout=io.StringIO("")))


if __name__ == "__main__":
    unittest.main()
