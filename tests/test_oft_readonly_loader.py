import hashlib
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from acaa_goal03 import oft_checkpoint_audit as audit
from acaa_goal03 import oft_readonly_loader as loader
from test_oft_checkpoint_audit import make_checkpoint, manifest_for


class ReadOnlyLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.checkpoint = base / "checkpoint"
        self.runtime = base / "runtime"
        self.checkpoint.mkdir()
        self.runtime.mkdir()
        make_checkpoint(self.checkpoint)
        pins = {name: hashlib.sha256((self.checkpoint / name).read_bytes()).hexdigest()
                for name in audit.PINNED_LFS_SHA256}
        pin_patch = patch.dict(audit.PINNED_LFS_SHA256, pins, clear=True)
        pin_patch.start()
        self.addCleanup(pin_patch.stop)
        env = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        for key in ("HF_HOME", "HF_HUB_CACHE", "HF_MODULES_CACHE",
                    "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
            env[key] = str(self.runtime / key.lower())
        env_patch = patch.dict(os.environ, env, clear=True)
        env_patch.start()
        self.addCleanup(env_patch.stop)
        self.manifest = manifest_for(self.checkpoint)
        self.torch = MagicMock()
        self.torch.cuda.is_available.return_value = True
        self.torch.cuda.device_count.return_value = 1
        self.torch.cuda.is_bf16_supported.return_value = True
        self.torch.load.return_value = {"module.weight": 1}
        self.model = MagicMock()
        self.model.llm_dim = 4096
        self.model.eval.return_value = self.model
        self.model.to.return_value = self.model
        self.model_factory = MagicMock()
        self.model_factory.from_pretrained.return_value = self.model
        self.processor_factory = MagicMock()
        self.head = MagicMock()
        self.head.to.return_value = self.head
        self.head.eval.return_value = self.head
        self.proprio = MagicMock()
        self.proprio.to.return_value = self.proprio
        self.proprio.eval.return_value = self.proprio
        self.head_type = MagicMock(return_value=self.head)
        self.proprio_type = MagicMock(return_value=self.proprio)
        self.constants = SimpleNamespace(NUM_ACTIONS_CHUNK=8, ACTION_DIM=7, PROPRIO_DIM=8,
                                         ACTION_PROPRIO_NORMALIZATION_TYPE="bounds_q99")
        self.deps = loader.Dependencies(self.torch, self.model_factory, self.processor_factory,
                                        self.head_type, self.proprio_type, self.constants)

    def load(self):
        return loader.load_offline(self.checkpoint, self.manifest, self.runtime,
                                   "libero_spatial", _deps=self.deps)

    def test_local_only_components_and_unchanged_checkpoint(self):
        before = {p.name: p.read_bytes() for p in self.checkpoint.iterdir()}
        result = self.load()
        after = {p.name: p.read_bytes() for p in self.checkpoint.iterdir()}
        self.assertEqual(before, after)
        self.assertEqual(result["unnorm_key"], "libero_spatial_no_noops")
        self.assertIs(result["model"], self.model)
        self.model.vision_backbone.set_num_images_in_input.assert_called_once_with(2)
        self.model_factory.from_pretrained.assert_called_once_with(
            str(self.checkpoint.resolve()), torch_dtype=self.torch.bfloat16,
            low_cpu_mem_usage=True, local_files_only=True, trust_remote_code=True)
        self.processor_factory.from_pretrained.assert_called_once_with(
            str(self.checkpoint.resolve()), local_files_only=True, trust_remote_code=True)
        self.head.load_state_dict.assert_called_once_with({"weight": 1}, strict=True)
        self.proprio.load_state_dict.assert_called_once_with({"weight": 1}, strict=True)
        self.assertEqual(self.torch.load.call_count, 2)
        for call in self.torch.load.call_args_list:
            self.assertEqual(call.kwargs, {"map_location": "cpu", "weights_only": True})

    def test_cache_outside_runtime_is_rejected(self):
        with patch.dict(os.environ, {"HF_MODULES_CACHE": str(self.checkpoint / "modules")}):
            with self.assertRaisesRegex(ValueError, "escapes runtime"):
                self.load()
        self.model_factory.from_pretrained.assert_not_called()

    def test_offline_mode_is_required(self):
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "0"}):
            with self.assertRaisesRegex(ValueError, "Offline mode"):
                self.load()
        self.model_factory.from_pretrained.assert_not_called()

    def test_multiple_gpus_are_rejected_before_loading(self):
        self.torch.cuda.device_count.return_value = 2
        with self.assertRaisesRegex(ValueError, "Exactly one"):
            self.load()
        self.model_factory.from_pretrained.assert_not_called()

    def test_upstream_platform_detection(self):
        loader.check_upstream_platform(["openvla_bridge.py", "--suite", "libero_spatial"])
        loader.check_upstream_platform(["run_goal03.py"])
        with self.assertRaisesRegex(ValueError, "non-LIBERO"):
            loader.check_upstream_platform(["openvla_bridge.py"])
        with self.assertRaisesRegex(ValueError, "non-LIBERO"):
            loader.check_upstream_platform(["run_goal03.py", "--robot", "aloha"])

    def test_wrong_runtime_constants_are_rejected(self):
        self.constants.PROPRIO_DIM = 7
        with self.assertRaisesRegex(ValueError, "runtime constants"):
            self.load()
        self.model_factory.from_pretrained.assert_not_called()

    def test_component_key_collision_is_rejected(self):
        self.torch.load.return_value = {"weight": 1, "module.weight": 2}
        with self.assertRaisesRegex(ValueError, "Duplicate component"):
            self.load()
        self.head.load_state_dict.assert_not_called()


if __name__ == "__main__":
    unittest.main()
