import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import mock_open, patch

from acaa_goal03.runtime_interface_audit import InterfaceRecorder, metadata


class Tensor:
    def __init__(self, shape):
        self.shape, self.dtype = shape, "test-float"


class Parameter:
    requires_grad = True

    def numel(self):
        return 7


class Module:
    training = False

    def __init__(self):
        self.hooks = []

    def parameters(self):
        return [Parameter()]

    def register_forward_hook(self, hook, with_kwargs):
        self.hooks.append(hook)
        return SimpleNamespace(remove=lambda: None)

    def fire(self, args, kwargs, output):
        for hook in self.hooks:
            hook(self, args, kwargs, output)

    def predict_action(self, hidden):
        return Tensor([1, 8, 7])


class InterfaceAuditTests(unittest.TestCase):
    def test_captures_shapes_without_tensor_values(self):
        model, head, proprio = Module(), Module(), Module()
        model.vision_backbone, model.projector, model.language_model = Module(), Module(), Module()
        capture = InterfaceRecorder((model, head, proprio, None, object()), Path("unused.json"))
        model.vision_backbone.fire((Tensor([1, 12, 4, 4]),), {}, Tensor([1, 4, 8]))
        model.projector.fire((Tensor([1, 4, 8]),), {}, Tensor([1, 4, 16]))
        proprio.fire((Tensor([1, 8]),), {}, Tensor([1, 16]))
        model.language_model.fire((), {"inputs_embeds": Tensor([1, 70, 16])},
                                  SimpleNamespace(hidden_states=[Tensor([1, 70, 16])]))
        opener = mock_open()
        with patch.object(Path, "open", opener):
            head.predict_action(Tensor([1, 56, 16]))
        self.assertTrue(capture.finished)
        self.assertEqual(capture.records["action_queries"]["input"]["shape"], [1, 56, 16])
        self.assertEqual(capture.result["parameters"]["backbone"]["total"], 7)
        self.assertEqual(metadata(Tensor([1, 2])), {"shape": [1, 2], "dtype": "test-float"})
        self.assertNotIn("object at", json.dumps(capture.result))
        capture.close()


if __name__ == "__main__":
    unittest.main()
