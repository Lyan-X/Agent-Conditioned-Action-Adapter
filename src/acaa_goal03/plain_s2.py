"""Language-only diagnostic with legal retrieved results presented as plain text."""
import contextlib
import json
import re
import time

from acaa_goal03.benchmark import semantic_check, structured_trace
from acaa_goal03.fast_rua import parse_reply


def plain_messages(case, image, strong):
    _, _, trace = structured_trace(case)
    system = ("Write one complete English instruction for the robot using the provided lookup results. "
              "Return plain text only. Do not call tools or output code, coordinates, or motor commands.")
    if strong:
        system += " Preserve the target, destination, order, all constraints, and the latest valid corrections."
    user = case.instruction + "\nRecorded lookup results:\n" + json.dumps(trace, sort_keys=True)
    messages = [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": [{"type": "image", "image": image},
                                              {"type": "text", "text": user}]}]
    return messages, trace


def generate(case, image, strong, processor, model, torch):
    messages, trace = plain_messages(case, image, strong)
    inputs = processor.apply_chat_template(messages, tools=None, tokenize=True,
        add_generation_prompt=True, return_dict=True, return_tensors="pt",
        enable_thinking=False).to("cuda:0")
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=192, do_sample=False)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    ids = output[0, inputs["input_ids"].shape[1]:]
    reply = processor.tokenizer.decode(ids, skip_special_tokens=False)
    status, final = "tool_call_or_parse_error", ""
    try:
        calls = parse_reply(reply)
        if not calls:
            final = re.sub(r"<\|(?:im_end|endoftext|eot_id)\|>", "", reply).strip()
            status = "truncated" if ids.shape[0] >= 192 else ("completed" if final else "empty")
    except ValueError:
        pass
    return {"record_type": "generation", "intervention_version": "plain_text_v3",
            "case": case.key, "family": case.family, "layout": case.layout,
            "variant": case.variant, "arm": "P+" if strong else "P",
            "status": status, "final_text": final, "supplied_lookups": trace,
            "generated": [{"text": reply, "input_tokens": int(inputs["input_ids"].shape[1]),
                           "output_tokens": int(ids.shape[0])}],
            "model_seconds": seconds,
            "semantic_screen": semantic_check(final, case) if final else {"status": "review"}}


def main():
    import acaa_goal03.supplied_s2 as base
    base.generate = generate
    base.main()


if __name__ == "__main__":
    main()
