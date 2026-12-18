"""Retry unregistered calls in the supplied-transcript diagnostic without executing them."""
import contextlib
import json
import re
import sys
import time

from acaa_goal03.fast_rua import parse_reply, text_message
from acaa_goal03.supplied_s2 import SUBMIT, supplied_messages


def handle_calls(calls, messages, trace):
    """Return a valid text submission or append error feedback for every other call."""
    if len(calls) == 1 and calls[0][0] == "submit_instruction":
        args = calls[0][1]
        if set(args) == {"text"} and isinstance(args["text"], str) and args["text"].strip():
            trace.append({"name": "submit_instruction", "arguments": args,
                          "result": {"accepted": True}, "error": None})
            return args["text"]
    messages.append({"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls]})
    for name, args in calls:
        error = "Invalid arguments" if name == "submit_instruction" else "Unregistered tool"
        result = {"error": error}
        trace.append({"name": name, "arguments": args, "result": result, "error": error})
        messages.append(text_message("tool", json.dumps(result, sort_keys=True)))
    return None


def generate(case, image, strong, processor, model, torch):
    from acaa_goal03.benchmark import semantic_check
    messages, supplied = supplied_messages(case, image, strong)
    generated, trace = [], []
    seconds, status, final = 0.0, "turn_limit", ""
    for _ in range(5):
        inputs = processor.apply_chat_template(messages, tools=[SUBMIT], tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors="pt",
            enable_thinking=False).to("cuda:0")
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=192, do_sample=False)
        torch.cuda.synchronize()
        seconds += time.perf_counter() - start
        ids = output[0, inputs["input_ids"].shape[1]:]
        reply = processor.tokenizer.decode(ids, skip_special_tokens=False)
        generated.append({"text": reply, "input_tokens": int(inputs["input_ids"].shape[1]),
                          "output_tokens": int(ids.shape[0])})
        try:
            calls = parse_reply(reply)
        except ValueError:
            status = "parse_error"
            break
        if not calls:
            final = re.sub(r"<\|(?:im_end|endoftext|eot_id)\|>", "", reply).strip()
            status = "truncated" if ids.shape[0] >= 192 else "completed"
            break
        submitted = handle_calls(calls, messages, trace)
        if submitted is not None:
            status, final = "completed", submitted
            break
    return {"record_type": "generation", "intervention_version": "retry_v2",
            "case": case.key, "family": case.family, "layout": case.layout,
            "variant": case.variant, "arm": "S+" if strong else "S",
            "status": status, "final_text": final, "supplied_lookups": supplied,
            "generated": generated, "tools": trace, "model_seconds": seconds,
            "semantic_screen": semantic_check(final, case) if final else {"status": "review"}}


def main():
    import acaa_goal03.supplied_s2 as base
    base.generate = generate
    base.main()


if __name__ == "__main__":
    main()
