"""Local-only Fast-RUA language pilot. No simulator or VLA-Adapter imports."""
import argparse
import contextlib
import hashlib
import json
import re
import sys
import time
from acaa_goal03.benchmark import make_case, semantic_check, tool_schema

MODEL_REVISION = "80e4eac50d9a9a63e3c828af3ab6b6ec41c4d101"
MODEL_SHA256 = "9df2b14eab3608b60ad6dbdf07471ec4c2b64304561edd988aeeeb713123aab2"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def text_message(role, text):
    return {"role": role, "content": [{"type": "text", "text": text}]}


def parse_reply(reply):
    """Accept documented XML-style calls and JSON tool calls. Never repair arguments."""
    calls = []
    for body in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", reply, re.S):
        xml = re.fullmatch(r"<function=([^>]+)>\s*(.*?)\s*</function>", body, re.S)
        if xml:
            pairs = re.findall(r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>", xml.group(2), re.S)
            if len({k for k, _ in pairs}) != len(pairs):
                raise ValueError("Duplicate parameter")
            name = xml.group(1).strip()
            arguments = {k.strip(): v.strip().strip('"').strip("'") for k, v in pairs}
        else:
            try:
                obj = json.loads(body)
                name, arguments = obj["name"], obj["arguments"]
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError("Invalid tool call") from exc
        if not isinstance(name, str) or not isinstance(arguments, dict):
            raise ValueError("Invalid tool call shape")
        calls.append((name, arguments))
    if reply.count("<tool_call>") != len(calls):
        raise ValueError("Unterminated tool call")
    return calls


def initial_messages(case, image, strong, guided=False, submit_tool=False):
    prompt = ("You are a robot-use agent. Use registered tools when needed. "
              "Return one complete natural-language instruction for the robot. "
              "Do not output coordinates or motor commands.")
    if guided and case.tools():
        prompt += (" For the active order, call lookup_order with order_id current.")
        if case.family == "C3":
            prompt += (" Use lookup_product for the returned product_id and lookup_destination "
                       "for the returned destination_id before writing the instruction.")
    if submit_tool:
        prompt += (" When the instruction is ready, call submit_instruction with the complete "
                   "natural-language instruction in its text argument. This tool only returns text.")
    if strong:
        prompt += (" Preserve the target, destination, order, all process constraints, "
                   "and the latest valid user corrections. Check that nothing is omitted.")
    messages = [text_message("system", prompt)]
    for role, text in case.history:
        messages.append(text_message(role, text))
    content = [{"type": "text", "text": case.instruction}]
    if image is not None:
        content.insert(0, {"type": "image", "image": image})
    messages.append({"role": "user", "content": content})
    return messages


def run_case(case, strong, image, processor, model, torch, guided=False, submit_tool=False):
    messages = initial_messages(case, image, strong, guided, submit_tool)
    schemas = [tool_schema(name) for name in case.tools()]
    if submit_tool:
        schemas.append({"type": "function", "function": {
            "name": "submit_instruction", "description": "Return the final robot instruction as text only.",
            "parameters": {"type": "object", "properties": {"text": {"type": "string"}},
                           "required": ["text"], "additionalProperties": False}}})
    trace, generated = [], []
    model_seconds = tool_seconds = 0.0
    status, final = "turn_limit", ""
    for _ in range(5):
        inputs = processor.apply_chat_template(
            messages, tools=schemas or None, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", enable_thinking=False).to("cuda:0")
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=192, do_sample=False)
        torch.cuda.synchronize()
        model_seconds += time.perf_counter() - start
        ids = output[0, inputs["input_ids"].shape[1]:]
        reply = processor.tokenizer.decode(ids, skip_special_tokens=False)
        generated.append({"text": reply, "input_tokens": int(inputs["input_ids"].shape[1]),
                          "output_tokens": int(ids.shape[0])})
        try:
            calls = parse_reply(reply)
        except ValueError as exc:
            status = "parse_error"
            trace.append({"error": str(exc)})
            break
        if not calls:
            final = re.sub(r"<\|(?:im_end|endoftext|eot_id)\|>", "", reply).strip()
            status = "truncated" if ids.shape[0] >= 192 else "completed"
            break
        if submit_tool and len(calls) == 1 and calls[0][0] == "submit_instruction":
            args = calls[0][1]
            if set(args) == {"text"} and isinstance(args["text"], str) and args["text"].strip():
                final = args["text"]
                status = "completed"
                trace.append({"name": "submit_instruction", "arguments": args,
                              "result": {"accepted": True}, "error": None, "kind": "submission"})
                break
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls]})
        for name, args in calls:
            start = time.perf_counter()
            try:
                result = case.dispatch(name, args)
                error = None
            except (ValueError, KeyError) as exc:
                result, error = {"error": str(exc)}, str(exc)
            tool_seconds += time.perf_counter() - start
            trace.append({"name": name, "arguments": args, "result": result, "error": error})
            messages.append(text_message("tool", json.dumps(result, sort_keys=True)))
    return {"case": case.key, "family": case.family, "layout": case.layout,
            "variant": case.variant, "arm": "G+" if strong else "G",
            "status": status, "final_text": final, "generated": generated, "tools": trace,
            "semantic_screen": semantic_check(final, case) if final else {"status": "review"},
            "model_seconds": model_seconds, "tool_seconds": tool_seconds}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--image", required=True, help="Historical image or directory of numbered PNGs")
    p.add_argument("--first-image-index", type=int, default=30)
    p.add_argument("--layouts", type=int, default=1, choices=(1, 4))
    p.add_argument("--guided", action="store_true", help="Prompt-guided tool selection diagnostic")
    p.add_argument("--submit-tool", action="store_true", help="Register a text-only final output tool")
    args = p.parse_args()
    import os
    from pathlib import Path
    model_dir = Path(args.model)
    image_path = Path(args.image)
    if image_path.is_dir():
        image_paths = [image_path / f"{args.first_image_index + i:03}.png" for i in range(args.layouts)]
    elif args.layouts == 1:
        image_paths = [image_path]
    else:
        raise ValueError("Multiple layouts require distinct numbered images")
    image_hashes = [sha256_file(path) for path in image_paths]
    if len(set(image_hashes)) != len(image_hashes):
        raise ValueError("Duplicate historical images")
    if sha256_file(model_dir / "model.safetensors") != MODEL_SHA256:
        raise RuntimeError("Fast-RUA checkpoint hash mismatch")
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        from PIL import Image
        from transformers import AutoModelForImageTextToText, AutoProcessor
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one checked idle GPU must be visible")
        start = time.perf_counter()
        processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(
            model_dir, dtype=torch.bfloat16, local_files_only=True,
            attn_implementation="sdpa", device_map={"": 0}).eval()
        torch.cuda.synchronize()
        load_seconds = time.perf_counter() - start
    print(json.dumps({"record_type": "session", "model_revision": MODEL_REVISION,
                      "model_sha256": MODEL_SHA256, "dtype": "bfloat16", "decoding": "greedy",
                      "load_seconds": load_seconds, "gpu": torch.cuda.get_device_name(0),
                      "image_sha256": image_hashes[0] if len(image_hashes) == 1 else None,
                      "image_sha256_list": image_hashes,
                      "tool_scaffold": "prompt_guided" if args.guided else "plain",
                      "submission_tool": args.submit_tool,
                      "image_scope": "previously exposed historical scene; language pilot only"},
                     ensure_ascii=True), flush=True)
    for index in range(args.layouts):
        with Image.open(image_paths[index]) as im:
            image = im.convert("RGB")
        for family in ("C1", "C3", "C5"):
            for variant in (0, 1):
                case = make_case(family, index, variant)
                for strong in (False, True):
                    with contextlib.redirect_stdout(sys.stderr):
                        result = run_case(case, strong, image, processor, model, torch, guided=args.guided,
                                          submit_tool=args.submit_tool)
                    result["record_type"] = "generation"
                    result["image_sha256"] = image_hashes[index]
                    print(json.dumps(result, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
