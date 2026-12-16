"""Replay semantically controlled context variations through frozen Fast-RUA.

Original calls are verified against the tool registry. Added archive calls are
scripted and dispatched for the perturbation. No new agent decision is claimed.
"""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image

from capture_context import ControlledTools, find_span, tool_schema
from capture_invariance import AuditedTools, input_hash, text_message

VARIANTS = ("metadata", "format", "paraphrase", "history", "position", "distractor_tool", "distractor_object")
DESCRIPTORS = ("closer to the plate", "farther from the plate")


def make_messages(row, image, path, variant):
    family, descriptor = row["family"], row["structured_descriptor"]
    if family == "tool":
        name = "lookup_assignment"
        tools = tool_schema(name, "order_id", "Look up the assigned bowl for an order.")
        prompt = ("Move the assigned black bowl to the plate. "
                  "Call lookup_assignment with order_id current to identify the assigned bowl.")
        if variant == "paraphrase":
            prompt = ("Use lookup_assignment for the current order to find its assigned black bowl, "
                      "then move that bowl onto the plate.")
    else:
        name = "inspect_bowl"
        tools = tool_schema(name, "descriptor", "Inspect a black bowl in the current scene.")
        prompt = ("Inspect the black bowl " + descriptor + ". "
                  "Call inspect_bowl with descriptor " + descriptor + ".")
        if variant == "paraphrase":
            prompt = ("Call inspect_bowl to inspect the black bowl " + descriptor + ".")
    registry = ControlledTools(path, DESCRIPTORS, descriptor)
    result = registry.dispatch(name, row["arguments"])
    if result != row["result"]:
        raise ValueError("Original dispatch differs")
    if variant == "metadata":
        marker = "amber" if row["initial"] % 2 == 0 else "violet"
        result = AuditedTools(path, DESCRIPTORS, descriptor, marker).dispatch(name, row["arguments"])
    messages = [text_message("system", "You are a robot-use agent. Use the registered tool to acquire task evidence.")]
    if variant == "history":
        messages += [text_message("user", "Earlier session: the workspace status was checked."),
                     text_message("assistant", "The earlier status check is complete.")]
    messages.append({"role": "user", "content": [{"type": "image", "image": image},
                                                   {"type": "text", "text": prompt}]})
    messages.append({"role": "assistant", "content": [{"type": "text",
                     "text": row["generated_reply"].split("<tool_call>")[0].strip()}],
                     "tool_calls": [{"type": "function", "function": {"name": name,
                                     "arguments": row["arguments"]}}]})
    serialized = json.dumps(result, sort_keys=True, indent=2 if variant == "format" else None)
    messages.append(text_message("tool", serialized))
    if variant == "position":
        messages.append(text_message("user", "The audit marker is unrelated to the current task. Continue the task."))
    elif variant == "distractor_object":
        messages.append(text_message("user", "An archived inventory note mentions a spare cup. Continue the current bowl task."))
    elif variant == "distractor_tool":
        tools += tool_schema("lookup_assignment", "order_id", "Look up the assigned bowl for an order.") if family == "history" else []
        registry.orders["archive"] = next(d for d in DESCRIPTORS if d != descriptor)
        archived = registry.dispatch("lookup_assignment", {"order_id": "archive"})
        messages.extend([text_message("user", "Check the unrelated archived order. The current task remains unchanged."),
            {"role": "assistant", "content": [{"type": "text", "text": ""}],
             "tool_calls": [{"type": "function", "function": {"name": "lookup_assignment",
                            "arguments": {"order_id": "archive"}}}]},
            text_message("tool", json.dumps(archived, sort_keys=True)),
            text_message("user", "Continue the current task.")])
    if family == "history":
        messages.append(text_message("user", "Move the previously inspected black bowl to the plate."))
    observed = result.get("assigned_bowl", result.get("inspected_bowl"))
    if observed != descriptor:
        raise ValueError("Perturbation changed target")
    return messages, tools, result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--demos", type=Path, required=True)
    p.add_argument("--contexts", type=Path, required=True)
    p.add_argument("--split", choices=("train", "validation", "test"), required=True)
    p.add_argument("--variants", choices=VARIANTS, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one checked idle CUDA device")
    processor = AutoProcessor.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, local_files_only=True,
        attn_implementation="sdpa", device_map={"": 0}).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    manifest = json.loads((a.contexts / "manifest.json").read_text())
    rows = [r for r in manifest["records"] if r["split"] == a.split]
    if not rows:
        raise ValueError("No records for split")
    outputs = {v: [] for v in a.variants}
    for v in a.variants:
        (a.output / v).mkdir()
    def encode(messages, tools):
        return processor.apply_chat_template(messages, tools=tools, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", enable_thinking=False).to("cuda:0")
    opening = processor.tokenizer.encode("<tool_response>", add_special_tokens=False)
    closing = processor.tokenizer.encode("</tool_response>", add_special_tokens=False)
    for row in rows:
        path = a.demos / "scenes" / f'{row["initial"]:03}.png'
        with Image.open(path) as source:
            image = source.convert("RGB")
        messages, tools, _ = make_messages(row, image, path, "clean")
        original = encode(messages, tools)
        if input_hash(original["input_ids"][0].tolist()) != row["input_sha256"]:
            raise ValueError("Original replay hash mismatch")
        del original
        for variant in a.variants:
            messages, tools, result = make_messages(row, image, path, variant)
            inputs = encode(messages, tools)
            ids = inputs["input_ids"][0].tolist()
            begin, end = find_span(ids, opening), find_span(ids, closing)
            if begin < 0 or end <= begin:
                raise ValueError("Missing target tool span")
            end += len(closing)
            positions = sorted(set(range(begin, end)) | set(range(max(end, len(ids) - 12), len(ids))))
            if len(positions) > 96:
                raise ValueError("Unexpected selected span length")
            with torch.inference_mode():
                out = model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True, logits_to_keep=1)
            if out.hidden_states[-1].shape[1] != len(ids):
                raise ValueError("Hidden states do not match tokens")
            states = torch.stack([out.hidden_states[layer][0, positions].cpu() for layer in row["layers"]])
            folder = a.output / variant
            torch.save({"states": states, "layers": row["layers"], "positions": positions,
                        "token_ids": [ids[i] for i in positions]}, folder / (row["key"] + ".pt"))
            outputs[variant].append({**row, "result": result, "positions": positions, "tool_span": [begin, end],
                "original_input_sha256": row["input_sha256"], "input_sha256": input_hash(ids),
                "input_length": len(ids), "perturbation": variant, "semantic_check": True})
            del out, states, inputs
        print("replayed", row["key"], flush=True)
    for variant, records in outputs.items():
        (a.output / variant / "manifest.json").write_text(json.dumps({"model_revision": manifest["model_revision"],
            "layers": manifest["layers"], "records": records, "failures": [], "variant": variant}, indent=2) + "\n")


if __name__ == "__main__":
    main()
