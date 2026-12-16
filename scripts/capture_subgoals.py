"""Generate actual textual subgoals from recorded, executed agent tool turns."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from PIL import Image
import torch

from capture_context import ControlledTools
from measure_interfaces import message, setup_turn, sync
from policy_runtime import SUBGOAL_PROMPT


def digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--demos", type=Path, required=True)
    p.add_argument("--contexts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Select one checked idle CUDA device")
    from transformers import AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16,
        local_files_only=True, attn_implementation="sdpa", device_map={"": 0}).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    manifest = json.loads((a.contexts / "manifest.json").read_text())
    records = []
    def encode(messages, schema):
        return processor.apply_chat_template(messages, tools=schema, tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors="pt",
            enable_thinking=False).to("cuda:0")
    for row in manifest["records"]:
        path = a.demos / "scenes" / f'{row["initial"]:03}.png'
        with Image.open(path) as im:
            image = im.convert("RGB")
        name, schema, messages = setup_turn(row, image)
        registry = ControlledTools(path, ["closer to the plate", "farther from the plate"],
                                   row["structured_descriptor"])
        returned = registry.dispatch(name, row["arguments"])
        if returned != row["result"]:
            raise ValueError("Tool result differs from the recorded call")
        messages.extend([
            {"role": "assistant", "content": [{"type": "text", "text":
                row["generated_reply"].split("<tool_call>")[0].strip()}],
             "tool_calls": [{"type": "function", "function": {"name": name, "arguments": row["arguments"]}}]},
            message("tool", json.dumps(returned, sort_keys=True))])
        if row["family"] == "history":
            messages.append(message("user", "Move the previously inspected black bowl to the plate."))
        original = encode(messages, schema)
        if digest(original["input_ids"][0].tolist()) != row["input_sha256"]:
            raise ValueError("Original replay token hash differs")
        del original
        messages.append(message("user", SUBGOAL_PROMPT))
        sync()
        start = time.perf_counter()
        inputs = encode(messages, schema)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=48, do_sample=False)
        sync()
        seconds = time.perf_counter() - start
        output = generated[0, inputs["input_ids"].shape[1]:]
        text = processor.tokenizer.decode(output, skip_special_tokens=True).strip()
        records.append({**row, "generated_subgoal": text, "subgoal_seconds": seconds,
                        "subgoal_tokens": int(output.numel())})
        (a.output / "partial.json").write_text(json.dumps(records, indent=2) + "\n")
        print("generated", row["key"], flush=True)
    result = {"model_revision": manifest["model_revision"], "records": records,
              "failures": [], "source": "Actual recorded tool results replayed before subgoal generation"}
    (a.output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
