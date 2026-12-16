"""Replay real recorded calls with task-irrelevant tool metadata.

The tool is executed again against the same controlled registry. The recorded
agent output is reused and the original replay token hash is verified. Only
the tool's audit marker changes. No new agent decision is claimed.
"""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image
from capture_context import ControlledTools, find_span, tool_schema


class AuditedTools(ControlledTools):
    def __init__(self, image_path, descriptors, assignment, marker):
        super().__init__(image_path, descriptors, assignment)
        self.marker = marker

    def dispatch(self, name, params):
        return {**super().dispatch(name, params), "audit_marker": self.marker}


def text_message(role, text):
    return {"role": role, "content": [{"type": "text", "text": text}]}


def input_hash(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--demos", type=Path, required=True)
    p.add_argument("--contexts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=["validation", "test"], default="test")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one checked idle CUDA device")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True,
        attn_implementation="sdpa", device_map={"": 0}).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    manifest = json.loads((args.contexts / "manifest.json").read_text())
    rows = [r for r in manifest["records"] if r["split"] == args.split]
    if not rows:
        raise ValueError("No rows in requested split")
    output = []
    for row in rows:
        initial, family = row["initial"], row["family"]
        descriptor = row["structured_descriptor"]
        path = args.demos / "scenes" / f"{initial:03}.png"
        with Image.open(path) as source:
            image = source.convert("RGB")
        if family == "tool":
            name = "lookup_assignment"
            tools = tool_schema(name, "order_id", "Look up the assigned bowl for an order.")
            prompt = ("Move the assigned black bowl to the plate. "
                      "Call lookup_assignment with order_id current to identify the assigned bowl.")
        else:
            name = "inspect_bowl"
            tools = tool_schema(name, "descriptor", "Inspect a black bowl in the current scene.")
            prompt = ("Inspect the black bowl " + descriptor + ". "
                      "Call inspect_bowl with descriptor " + descriptor + ".")
        registry = ControlledTools(path, ["closer to the plate", "farther from the plate"], descriptor)
        original = registry.dispatch(name, row["arguments"])
        if original != row["result"]:
            raise ValueError("Recorded tool return does not match actual dispatch")
        marker = "amber" if initial % 2 == 0 else "violet"
        audited = AuditedTools(path, registry.descriptors, descriptor, marker)
        changed = audited.dispatch(name, row["arguments"])
        def encode(returned):
            messages = [
                text_message("system", "You are a robot-use agent. Use the registered tool to acquire task evidence."),
                {"role": "user", "content": [{"type": "image", "image": image},
                    {"type": "text", "text": prompt}]},
                {"role": "assistant", "content": [{"type": "text",
                    "text": row["generated_reply"].split("<tool_call>")[0].strip()}],
                 "tool_calls": [{"type": "function", "function": {"name": name, "arguments": row["arguments"]}}]},
                text_message("tool", json.dumps(returned, sort_keys=True))]
            if family == "history":
                messages.append(text_message("user", "Move the previously inspected black bowl to the plate."))
            return processor.apply_chat_template(messages, tools=tools, tokenize=True,
                add_generation_prompt=True, return_dict=True, return_tensors="pt",
                enable_thinking=False).to("cuda:0")
        original_inputs = encode(original)
        if input_hash(original_inputs["input_ids"][0].tolist()) != row["input_sha256"]:
            raise ValueError("Original replay token hash differs")
        replay = encode(changed)
        ids = replay["input_ids"][0].tolist()
        opening = processor.tokenizer.encode("<tool_response>", add_special_tokens=False)
        closing = processor.tokenizer.encode("</tool_response>", add_special_tokens=False)
        begin, end = find_span(ids, opening), find_span(ids, closing)
        if begin < 0 or end <= begin:
            raise ValueError("Missing tool return span")
        end += len(closing)
        positions = sorted(set(range(begin, end)) | set(range(max(end, len(ids) - 12), len(ids))))
        if len(positions) > 96:
            raise ValueError("Unexpectedly long tool return")
        with torch.inference_mode():
            out = model(**replay, output_hidden_states=True, use_cache=False, return_dict=True, logits_to_keep=1)
        if out.hidden_states[-1].shape[1] != len(ids):
            raise ValueError("Token and hidden-state lengths differ")
        states = torch.stack([out.hidden_states[layer][0, positions].cpu() for layer in row["layers"]])
        torch.save({"states": states, "layers": row["layers"], "positions": positions,
                    "token_ids": [ids[i] for i in positions]}, args.output / (row["key"] + ".pt"))
        output.append({**row, "result": changed, "positions": positions, "tool_span": [begin, end],
                       "input_sha256": input_hash(ids), "original_input_sha256": row["input_sha256"],
                       "nuisance_marker": marker})
        del out, states, replay, original_inputs
        print("replayed", row["key"], flush=True)
    (args.output / "manifest.json").write_text(json.dumps({
        "model_revision": manifest["model_revision"], "layers": manifest["layers"],
        "records": output, "failures": [], "variant": "irrelevant tool audit marker"}, indent=2) + "\n")


if __name__ == "__main__":
    main()
