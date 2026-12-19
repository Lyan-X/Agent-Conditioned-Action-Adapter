import hashlib
import importlib.util
from pathlib import Path
import shlex
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

from acaa_goal03 import paired_aligned_readonly_runtime as runtime

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "readonly_launcher", ROOT / "scripts/launch_goal03_paired_aligned_readonly.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class ReadonlyTests(unittest.TestCase):
    def test_sandbox_and_ssh(self):
        scope = {"__name__": "test_outer"}
        exec(compile(launcher.OUTER, "<outer>", "exec"), scope)
        standard = {"/dev/null", "/dev/urandom", "/dev/random", "/dev/zero"}
        exists = lambda p: p in standard | {"/dev/shm", "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia3"}
        args = scope["sandbox_command"]("/venv/python", exists, lambda p: False, ["/dev/nvidia3"])
        self.assertIn("--unshare-net", args)
        self.assertIn("--die-with-parent", args)
        self.assertEqual(args[args.index("--ro-bind") + 1:args.index("--ro-bind") + 3], ["/", "/"])
        self.assertNotIn("--bind", args)
        for i, arg in enumerate(args):
            if arg == "--dev-bind":
                self.assertTrue(args[i + 1].startswith("/dev/nvidia") or args[i + 1] in standard)
        self.assertTrue(all(p in args for p in standard))
        compile(scope["INNER"], "<inner>", "exec")
        with self.assertRaises(RuntimeError):
            scope["sandbox_command"]("/venv/python", lambda p: False, lambda p: False, [])
        ssh = launcher.command({"host": "authorized", "remote_python": "/venv/python"})
        self.assertIn("StrictHostKeyChecking=yes", ssh)
        self.assertIn("ClearAllForwardings=yes", ssh)
        self.assertEqual(shlex.split(ssh[-1])[-1], launcher.OUTER)

    def test_mount_guard(self):
        runtime.require_readonly(("/",), lambda p: SimpleNamespace(f_flag=1))
        with self.assertRaisesRegex(RuntimeError, "mount"):
            runtime.require_readonly(("/",), lambda p: SimpleNamespace(f_flag=0))

    def test_live_gpu_selection_and_race(self):
        rows = ("0, GPU-a, NVIDIA RTX 4090, pci-a, 16, 24564, 0\n"
                "1, GPU-b, NVIDIA RTX 4090, pci-b, 16, 24564, 0\n"
                "2, GPU-c, NVIDIA RTX 4090, pci-c, 16, 24564, 0\n")
        def preflight(i, egl, reserved):
            if i == 1:
                raise RuntimeError("Selected GPU is reserved or busy")
            return dict(index=i, egl=egl)
        bridge = SimpleNamespace(egl_pci_devices=lambda: {3: "pci-a", 4: "pci-b", 5: "pci-c"},
                                 canonical_pci=lambda x: x, preflight_gpu=preflight)
        with patch.object(runtime.subprocess, "check_output", side_effect=[rows, "GPU-a, 123\n"]):
            self.assertEqual(runtime.select_idle_gpu(bridge, [])(-1, -1, []), dict(index=2, egl=5))
        with patch.object(runtime.subprocess, "check_output", side_effect=[rows, ""]):
            with self.assertRaisesRegex(RuntimeError, "No verified idle"):
                runtime.select_idle_gpu(bridge, ["GPU-a", "GPU-b", "GPU-c"])(-1, -1, [])

    def test_storage_only_counts_totals(self):
        with patch.object(runtime.subprocess, "check_output", side_effect=["100\town", "200\tpeer"]) as du:
            result = runtime.storage_preflight("/own", "/peer", 1000, 0)
        self.assertEqual(result["peer_bytes"], 200)
        self.assertEqual(du.call_args_list, [call(["du", "-sb", "--", "/own"], text=True),
                                            call(["du", "-sb", "--", "/peer"], text=True)])
        with patch.object(runtime.subprocess, "check_output", side_effect=["100", "200"]):
            with self.assertRaisesRegex(RuntimeError, "ceiling"):
                runtime.storage_preflight("/own", "/peer", 20 * 1024 ** 3, 0)
        with self.assertRaises(ValueError):
            runtime.storage_preflight("/own", "/own/peer", 0, 0)

    def test_bundle_hashes_before_execution(self):
        modules = {name: "value = 1" for name in runtime.MODULES}
        hashes = {name: hashlib.sha256(s.encode()).hexdigest() for name, s in modules.items()}
        payload = {"module_order": runtime.MODULES, "modules": modules, "module_sha256": hashes}
        hashes[runtime.MODULES[-1]] = "0" * 64
        with self.assertRaisesRegex(ValueError, "hash"):
            runtime.install_modules(payload)
        hashes[runtime.MODULES[-1]] = hashlib.sha256(b"value = 1").hexdigest()
        with patch.dict(sys.modules):
            for name in list(sys.modules):
                if name == "acaa_goal03" or name.startswith("acaa_goal03."):
                    del sys.modules[name]
            bridge, runner = runtime.install_modules(payload)
            self.assertEqual((bridge.value, runner.value), (1, 1))

    def test_payload_omits_connection_fields(self):
        config = dict(host="private", remote_python="/python", project_root="/own",
                      peer_project_root="/peer", model="/own/model", reserved_bytes=0, reserved_uuids=[])
        with patch.object(launcher.runpy, "run_path", return_value={"payload_for": lambda *a: {}}):
            p = launcher.build_payload(config, "protocol", "bundle")
            self.assertNotIn("host", p["config"])
            self.assertNotIn("remote_python", p["config"])


if __name__ == "__main__":
    unittest.main()
