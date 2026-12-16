"""Run a real, pinned Fast-RUA tool-return and hidden-state compatibility gate.

Requires a local checkpoint, Fast-RUA's installed harness source, and a real
LIBERO probe scene. The result is a compatibility test, not a success-rate test.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path


def digest(values):
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def find_span(ids, needle):
    return next((i for i in range(len(ids) - len(needle) + 1)
                 if ids[i:i + len(needle)] == needle), -1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--harness", type=Path, required=True)
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.harness))

    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from rua_harness.kernel.host import Kernel
    import ast
    source = (args.harness / "rua_harness/runtime/episode.py").read_text()
    declarations = ast.parse(source).body
    tool_assignment = next(n for n in declarations if isinstance(n, ast.Assign)
                           and any(isinstance(t, ast.Name) and t.id == "TOOLS" for t in n.targets))
    TOOLS = ast.literal_eval(tool_assignment.value)

    scene = json.loads((args.scene / "scene.json").read_text())
    image = Image.open(args.scene / "agentview_image.png").convert("RGB")
    state = {"eef_position": scene["eef_position"],
             "eef_quaternion": scene["eef_quaternion"],
             "gripper": scene["gripper"], "control_hz": scene["control_freq"]}
    calls = []

    def dispatch(name, positional, keyword):
        if name != "state" or positional or keyword:
            raise ValueError("Only the read-only robot.state() tool is available in this gate")
        calls.append({"name": name, "result": state})
        return state

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one checked, idle CUDA device")
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True,
        attn_implementation="sdpa", device_map={"": 0}).eval()
    load_s = time.perf_counter() - start
    for param in model.parameters():
        param.requires_grad_(False)

    messages = [
        {"role": "system", "content": "You are a robot-use agent. Use the available tools to inspect the real robot before planning."},
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "Task: " + scene["instruction"] +
             ". Before planning, call the python tool with code print(robot.state()) to inspect the current robot state. Use the returned state in your next turn."}]}]

    def encode(msgs):
        normalized = []
        for msg in msgs:
            item = dict(msg)
            if isinstance(item["content"], str):
                item["content"] = [{"type": "text", "text": item["content"]}]
            normalized.append(item)
        batch = processor.apply_chat_template(
            normalized, tools=TOOLS, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", enable_thinking=False)
        return batch.to("cuda:0")

    inputs = encode(messages)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=192, do_sample=False)
    torch.cuda.synchronize()
    generation_s = time.perf_counter() - start
    new_ids = generated[0, inputs["input_ids"].shape[1]:]
    reply = processor.tokenizer.decode(new_ids, skip_special_tokens=False)
    match = re.search(r"<function=python>\s*<parameter=code>\s*(.*?)\s*</parameter>\s*</function>", reply, re.S)
    report = {"model_revision": "80e4eac50d9a9a63e3c828af3ab6b6ec41c4d101",
              "scene_suite": scene["suite"], "scene_task": scene["task_id"],
              "scene_initial": scene["initial_id"], "prompted_tool": True,
              "generated_reply": reply, "load_seconds": load_s,
              "generation_seconds": generation_s}
    if not match:
        report["status"] = "no_valid_generated_python_call"
        (args.output / "report.json").write_text(json.dumps(report, indent=2))
        raise RuntimeError("Model did not generate a parseable native python call")
    code = match.group(1)
    kernel = Kernel(args.output / "workspace", dispatch, python=sys.executable,
                    cpu_s=10, idle_s=15, total_s=30)
    try:
        result = kernel.run(code)
    finally:
        kernel.close()
    report["tool"] = {"code": code, "output": result.output, "error": result.error,
                      "calls": calls, "kernel_calls": result.calls}
    if result.error or not calls:
        report["status"] = "tool_execution_failed"
        (args.output / "report.json").write_text(json.dumps(report, indent=2, default=str))
        raise RuntimeError("Generated tool did not execute the real read-only state call")
    messages.extend([
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "python", "arguments": {"code": code}}}]},
        {"role": "tool", "tool_call_id": "call_0", "content": result.output.strip()}])
    replay = encode(messages)
    ids = replay["input_ids"][0].tolist()
    open_ids = processor.tokenizer.encode("<tool_response>", add_special_tokens=False)
    close_ids = processor.tokenizer.encode("</tool_response>", add_special_tokens=False)
    begin = find_span(ids, open_ids)
    end = find_span(ids, close_ids)
    if begin < 0 or end <= begin:
        raise RuntimeError("Tool response tokens missing from the replay")
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        out = model(**replay, output_hidden_states=True, return_dict=True,
                    use_cache=False, logits_to_keep=1)
    torch.cuda.synchronize()
    forward_s = time.perf_counter() - start
    hidden = out.hidden_states
    if not hidden or hidden[-1].shape[1] != len(ids):
        raise RuntimeError("Hidden states do not align with replay tokens")
    layers = sorted({0, len(hidden) // 4, len(hidden) // 2, 3 * len(hidden) // 4, len(hidden) - 1})
    selected = torch.stack([hidden[i][0, begin:end + len(close_ids)].cpu() for i in layers])
    torch.save({"hidden_states": selected, "layer_indices": layers,
                "token_ids": ids[begin:end + len(close_ids)]}, args.output / "tool_return_states.pt")
    report.update({"status": "pass", "replay_tokens": len(ids),
                   "replay_input_sha256": digest(ids), "tool_token_span": [begin, end + len(close_ids)],
                   "hidden_layer_count": len(hidden), "selected_layers": layers,
                   "selected_shape": list(selected.shape), "forward_seconds": forward_s,
                   "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "gpu_name": torch.cuda.get_device_name(0)})
    (args.output / "report.json").write_text(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
