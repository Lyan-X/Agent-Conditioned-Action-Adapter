"""Observe shapes and parameter flags during one real OpenVLA inference."""
import argparse
import json
import os
from pathlib import Path


def metadata(value):
    if value is None:
        return None
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return {"shape": [int(n) for n in value.shape], "dtype": str(value.dtype)}
    if isinstance(value, (tuple, list)):
        return [metadata(v) for v in value]
    if isinstance(value, dict):
        return {str(k): metadata(v) for k, v in value.items()}
    return {"type": type(value).__name__}


def parameters(module):
    total = trainable = 0
    for parameter in module.parameters():
        count = int(parameter.numel())
        total += count
        if parameter.requires_grad:
            trainable += count
    return {"total": total, "requires_grad": trainable, "training": bool(module.training)}


class InterfaceRecorder:
    def __init__(self, components, output):
        model, head, proprio, noisy, processor = components
        if noisy is not None or not all((model, head, proprio)):
            raise ValueError("Expected the pinned LIBERO L1 components")
        self.output = Path(output)
        self.records, self.handles = {}, []
        self.finished = False
        self.result = {"scope": "One real inference, tensor metadata only",
            "parameters": {"backbone": parameters(model), "action_head": parameters(head),
                           "proprio_projector": parameters(proprio)},
            "modules": self.records, "optimizer_steps": 0}
        self.head = head
        self.original_predict = head.predict_action
        for name, module in (("vision_backbone", model.vision_backbone),
                ("vision_projector", model.projector), ("proprio_projector", proprio),
                ("language_model", model.language_model)):
            def hook(mod, args, kwargs, output, name=name):
                if name in self.records:
                    return
                value = output
                if name == "language_model":
                    value = {"last_hidden_state": output.hidden_states[-1]}
                self.records[name] = {"args": metadata(args),
                    "kwargs": {k: metadata(v) for k, v in kwargs.items()
                               if k in ("inputs_embeds", "attention_mask", "pixel_values")},
                    "output": metadata(value)}
            self.handles.append(module.register_forward_hook(hook, with_kwargs=True))

        def predict(hidden, *args, **kwargs):
            output = self.original_predict(hidden, *args, **kwargs)
            if not self.finished:
                self.records["action_queries"] = {"input": metadata(hidden), "output": metadata(output)}
                self.finished = True
                for handle in self.handles:
                    handle.remove()
                with self.output.open("x", encoding="utf8") as f:
                    json.dump(self.result, f, indent=2, sort_keys=True)
                    f.write("\n")
            return output
        head.predict_action = predict

    def close(self):
        self.head.predict_action = self.original_predict
        for handle in self.handles:
            handle.remove()


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--project-root", required=True)
    args, _ = parser.parse_known_args()
    root = Path(args.project_root).resolve(strict=True)
    output = Path(os.environ["ACAA_INTERFACE_AUDIT_OUTPUT"]).resolve()
    if root not in output.parents or output.exists():
        raise ValueError("Audit output must be a new file in the authorized project")
    from acaa_goal03 import verified_openvla_readonly, verified_openvla_nvidia
    original = verified_openvla_readonly.initialize_readonly
    recorders = []
    def initialize(cfg, state, module):
        components = original(cfg, state, module)
        recorders.append(InterfaceRecorder(components, output))
        return components
    verified_openvla_readonly.initialize_readonly = initialize
    try:
        verified_openvla_nvidia.main()
        if not recorders or not recorders[0].finished:
            raise RuntimeError("No action-query audit was produced")
    finally:
        verified_openvla_readonly.initialize_readonly = original
        for recorder in recorders:
            recorder.close()


if __name__ == "__main__":
    main()
