"""Execute controlled benchmark tools and capture Fast-RUA post-return states.

The simulated order registry and object catalog are actual Python dispatchers.
The model receives no simulator poses, actions or success labels.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

from PIL import Image


def tool_schema(name, argument, description):
    return [{"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {
            argument: {"type": "string"}}, "required": [argument]}}}]


def parse_call(reply, expected):
    pattern = r"<function=([^>]+)>\s*(.*?)\s*</function>"
    match = re.search(pattern, reply, re.S)
    if not match or match.group(1) != expected:
        raise ValueError("No valid call to " + expected)
    params = dict(re.findall(r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>", match.group(2), re.S))
    return {k: v.strip().strip(chr(34)).strip(chr(39)) for k, v in params.items()}


def find_span(ids, needle):
    return next((i for i in range(len(ids) - len(needle) + 1)
                 if ids[i:i + len(needle)] == needle), -1)


class ControlledTools:
    def __init__(self, image_path, descriptors, assignment):
        self.image_path = image_path
        self.descriptors = set(descriptors)
        self.orders = {"current": assignment}

    def lookup_assignment(self, order_id):
        if order_id not in self.orders:
            raise KeyError("Unknown order")
        return {"assigned_bowl": self.orders[order_id]}

    def inspect_bowl(self, descriptor):
        descriptor = descriptor.strip().removeprefix("the black bowl ").removeprefix("black bowl ")
        if descriptor not in self.descriptors:
            raise ValueError("Unknown bowl descriptor")
        # The catalog is derived from this actual scene. Verify the associated image is readable.
        with Image.open(self.image_path) as image:
            image.verify()
        return {"inspection": "complete", "inspected_bowl": descriptor}

    def dispatch(self, name, params):
        if name == "lookup_assignment":
            return self.lookup_assignment(params["order_id"])
        if name == "inspect_bowl":
            return self.inspect_bowl(params["descriptor"])
        raise ValueError("Unregistered tool")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--demos", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--last", type=int, required=True)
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
    layers = [8, 16, 24, 32]
    records = json.loads((args.demos / "manifest.json").read_text())["records"]
    records = [r for r in records if args.first <= r["initial"] < args.last]
    records.sort(key=lambda r: (r["initial"], r["descriptor"]))
    descriptors = ["closer to the plate", "farther from the plate"]
    results, failures = [], []

    def encode(messages, tools):
        return processor.apply_chat_template(messages, tools=tools, tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors="pt",
            enable_thinking=False).to("cuda:0")

    def text_message(role, text):
        return {"role": role, "content": [{"type": "text", "text": text}]}

    for row in records:
        if not row["outcome"]["success"]:
            failures.append({"initial": row["initial"], "descriptor": row["descriptor"],
                             "reason": "expert_failure"})
            continue
        for family in ("tool", "history"):
            initial, descriptor = row["initial"], row["descriptor"]
            image_path = args.demos / "scenes" / f"{initial:03}.png"
            with Image.open(image_path) as im:
                image = im.convert("RGB")
            registry = ControlledTools(image_path, descriptors, descriptor)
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
            messages = [text_message("system", "You are a robot-use agent. Use the registered tool to acquire task evidence."),
                        {"role": "user", "content": [{"type": "image", "image": image},
                                                   {"type": "text", "text": prompt}]}]
            started = time.perf_counter()
            try:
                torch.cuda.synchronize()
                stage = time.perf_counter()
                inputs = encode(messages, tools)
                with torch.inference_mode():
                    generated = model.generate(**inputs, max_new_tokens=96, do_sample=False)
                torch.cuda.synchronize()
                agent_seconds = time.perf_counter() - stage
                reply = processor.tokenizer.decode(
                    generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
                params = parse_call(reply, name)
                stage = time.perf_counter()
                returned = registry.dispatch(name, params)
                tool_seconds = time.perf_counter() - stage
                observed_descriptor = returned.get("assigned_bowl", returned.get("inspected_bowl"))
                if observed_descriptor != descriptor:
                    raise ValueError("Tool returned a different descriptor")
                messages.extend([
                    {"role": "assistant", "content": [{"type": "text", "text": reply.split("<tool_call>")[0].strip()}],
                     "tool_calls": [{"type": "function", "function": {"name": name, "arguments": params}}]},
                    text_message("tool", json.dumps(returned, sort_keys=True))])
                if family == "history":
                    messages.append(text_message("user", "Move the previously inspected black bowl to the plate."))
                torch.cuda.synchronize()
                stage = time.perf_counter()
                replay = encode(messages, tools)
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
                    out = model(**replay, output_hidden_states=True, use_cache=False,
                                return_dict=True, logits_to_keep=1)
                if out.hidden_states[-1].shape[1] != len(ids):
                    raise ValueError("Token and hidden-state lengths differ")
                torch.cuda.synchronize()
                selected = torch.stack([out.hidden_states[layer][0, positions].cpu() for layer in layers])
                replay_seconds = time.perf_counter() - stage
                key = f"{initial:03}_{'near' if descriptor.startswith('closer') else 'far'}_{family}"
                torch.save({"states": selected, "layers": layers, "positions": positions,
                            "token_ids": [ids[i] for i in positions]}, args.output / (key + ".pt"))
                text = "\n".join(m["role"] + ": " + " ".join(
                    part["text"] for part in m["content"] if part.get("type") == "text")
                    for m in messages)
                text += "\nassistant tool call: " + name + " " + json.dumps(params, sort_keys=True)
                record = {"key": key, "initial": initial, "family": family, "split": row["split"],
                          "demo": row["demo"], "text": text, "structured_descriptor": observed_descriptor,
                          "tool": name, "arguments": params, "result": returned, "generated_reply": reply,
                          "tool_span": [begin, end], "positions": positions, "layers": layers,
                          "input_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                          "agent_seconds": agent_seconds, "tool_seconds": tool_seconds,
                          "replay_seconds": replay_seconds, "seconds": time.perf_counter() - started}
                results.append(record)
                del out, selected, replay, inputs, generated
            except (ValueError, KeyError) as exc:
                failures.append({"initial": initial, "descriptor": descriptor, "family": family,
                                 "reason": str(exc), "generated_reply": locals().get("reply", "")})
            print("context", initial, descriptor, family, len(results), len(failures), flush=True)
    (args.output / "manifest.json").write_text(json.dumps({
        "model_revision": "80e4eac50d9a9a63e3c828af3ab6b6ec41c4d101",
        "layers": layers, "records": results, "failures": failures}, indent=2) + "\n")
    if failures:
        print("Context failures", len(failures), flush=True)


if __name__ == "__main__":
    main()
