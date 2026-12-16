"""Measure live observation-to-action interfaces and frozen-agent regression.

All informed trials generate and execute a real controlled tool call. The text
subgoal is a deterministic rendering of the returned descriptor. Model loading,
simulator reset and camera acquisition are outside the timing window.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch

from capture_context import ControlledTools, find_span, parse_call, tool_schema
from policy_runtime import SUBGOAL_PROMPT, canonical_text, subgoal_text, tokens
from waypoint_runtime import WaypointPolicy


def message(role, text):
    return {"role": role, "content": [{"type": "text", "text": text}]}


def digest_parameters(model):
    digest = hashlib.sha256()
    for name, param in model.named_parameters():
        digest.update((name + str(tuple(param.shape)) + str(param.dtype)).encode())
        flat = param.detach().reshape(-1)
        for i in range(0, flat.numel(), 8 * 1024 * 1024):
            chunk = flat[i:i + 8 * 1024 * 1024].to("cpu").contiguous().view(torch.uint8)
            digest.update(chunk.numpy().tobytes())
    return digest.hexdigest()


def sync():
    torch.cuda.synchronize()


def setup_turn(row, image):
    if row["family"] == "tool":
        name = "lookup_assignment"
        schema = tool_schema(name, "order_id", "Look up the assigned bowl for an order.")
        prompt = ("Move the assigned black bowl to the plate. "
                  "Call lookup_assignment with order_id current to identify the assigned bowl.")
    else:
        name = "inspect_bowl"
        schema = tool_schema(name, "descriptor", "Inspect a black bowl in the current scene.")
        prompt = ("Inspect the black bowl " + row["structured_descriptor"] + ". "
                  "Call inspect_bowl with descriptor " + row["structured_descriptor"] + ".")
    messages = [message("system", "You are a robot-use agent. Use the registered tool to acquire task evidence."),
                {"role": "user", "content": [{"type": "image", "image": image},
                                              {"type": "text", "text": prompt}]}]
    return name, schema, messages


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--demos", type=Path, required=True)
    p.add_argument("--contexts", type=Path, required=True)
    p.add_argument("--checkpoints", nargs="+", required=True, help="arm=checkpoint")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trials-per-family", type=int, default=5)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--regression", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Select one checked idle CUDA device")
    from transformers import AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    agent = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16,
        local_files_only=True, attn_implementation="sdpa", device_map={"": 0}).eval()
    for p in agent.parameters():
        p.requires_grad_(False)
    policies = {}
    for spec in args.checkpoints:
        arm, file = spec.split("=", 1)
        ckpt = torch.load(file, map_location="cpu", weights_only=True)
        if ckpt.get("kind") != "waypoint" or ckpt["config"]["arm"] != arm:
            raise ValueError("Expected matching waypoint checkpoint")
        policy = WaypointPolicy(**ckpt["config"]).cuda().eval()
        policy.load_state_dict(ckpt["model"])
        policies[arm] = (policy, ckpt["vocab"])
    required = {"current", "subgoal", "text", "structured", "latent"}
    if set(policies) not in (required, required | {"generated"}):
        raise ValueError("Provide the five original interfaces and optionally generated")
    rows = [r for r in json.loads((args.contexts / "manifest.json").read_text())["records"]
            if r["split"] == "validation"]
    chosen = []
    for family in ("tool", "history"):
        candidates = sorted([r for r in rows if r["family"] == family],
                            key=lambda r: (r["initial"], r["key"]))
        if len(candidates) < args.trials_per_family:
            raise ValueError("Insufficient validation contexts")
        chosen.extend(candidates[:args.trials_per_family])
    def encode(messages, schema):
        return processor.apply_chat_template(messages, tools=schema, tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors="pt",
            enable_thinking=False).to("cuda:0")
    baseline_hash = digest_parameters(agent) if args.regression else None
    fixed_inputs = fixed_logits = fixed_generation = None
    records, failures = [], []
    rng = random.Random(args.seed)
    for row in chosen:
        path = args.demos / "scenes" / f'{row["initial"]:03}.png'
        with Image.open(path) as im:
            scene_image = im.convert("RGB")
        with np.load(args.demos / "demos" / row["demo"]) as d:
            image = d["images"][0].copy()
            state = np.concatenate([d["states"][0], np.array([-1.0, 0.0], dtype=np.float32)])
            expert = d["actions"][0].copy()
        order = list(policies)
        rng.shuffle(order)
        for arm in order:
            policy, vocab = policies[arm]
            sync()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            agent_s = tool_s = interface_s = subgoal_s = 0.0
            context = mask = None
            try:
                if arm != "current":
                    name, schema, messages = setup_turn(row, scene_image)
                    stage = time.perf_counter()
                    inputs = encode(messages, schema)
                    with torch.inference_mode():
                        generated = agent.generate(**inputs, max_new_tokens=96, do_sample=False)
                    sync()
                    reply = processor.tokenizer.decode(generated[0, inputs["input_ids"].shape[1]:],
                                                       skip_special_tokens=False)
                    agent_s = time.perf_counter() - stage
                    params = parse_call(reply, name)
                    stage = time.perf_counter()
                    registry = ControlledTools(path, ["closer to the plate", "farther from the plate"],
                                               row["structured_descriptor"])
                    returned = registry.dispatch(name, params)
                    descriptor = returned.get("assigned_bowl", returned.get("inspected_bowl"))
                    if descriptor != row["structured_descriptor"]:
                        raise ValueError("Tool returned the wrong descriptor")
                    tool_s = time.perf_counter() - stage
                    stage = time.perf_counter()
                    if arm == "structured":
                        context = torch.tensor([[int(descriptor.startswith("farther"))]], device="cuda")
                    elif arm == "subgoal":
                        text = subgoal_text({"structured_descriptor": descriptor})
                        context = torch.tensor([[vocab.get(t, 1) for t in tokens(text)]], device="cuda")
                    else:
                        messages.extend([
                            {"role": "assistant", "content": [{"type": "text", "text": reply.split("<tool_call>")[0].strip()}],
                             "tool_calls": [{"type": "function", "function": {"name": name, "arguments": params}}]},
                            message("tool", json.dumps(returned, sort_keys=True))])
                        if row["family"] == "history":
                            messages.append(message("user", "Move the previously inspected black bowl to the plate."))
                        if arm == "generated":
                            messages.append(message("user", SUBGOAL_PROMPT))
                            stage_subgoal = time.perf_counter()
                            prompt = encode(messages, schema)
                            with torch.inference_mode():
                                output = agent.generate(**prompt, max_new_tokens=48, do_sample=False)
                            sync()
                            text = processor.tokenizer.decode(output[0, prompt["input_ids"].shape[1]:],
                                                              skip_special_tokens=True).strip()
                            subgoal_s = time.perf_counter() - stage_subgoal
                            context = torch.tensor([[vocab.get(t, 1) for t in (tokens(text) or ["<empty>"])]],
                                                   device="cuda")
                        elif arm == "text":
                            text = "\n".join(m["role"] + ": " + " ".join(
                                part["text"] for part in m["content"] if part.get("type") == "text")
                                for m in messages) + "\nassistant tool call: " + name + " " + json.dumps(params, sort_keys=True)
                            text = canonical_text({"text": text})
                            context = torch.tensor([[vocab.get(t, 1) for t in tokens(text)]], device="cuda")
                        else:
                            replay = encode(messages, schema)
                            ids = replay["input_ids"][0].tolist()
                            opening = processor.tokenizer.encode("<tool_response>", add_special_tokens=False)
                            closing = processor.tokenizer.encode("</tool_response>", add_special_tokens=False)
                            begin, end = find_span(ids, opening), find_span(ids, closing)
                            if begin < 0 or end <= begin:
                                raise ValueError("Missing tool return span")
                            end += len(closing)
                            positions = sorted(set(range(begin, end)) | set(range(max(end, len(ids) - 12), len(ids))))
                            with torch.inference_mode():
                                out = agent(**replay, output_hidden_states=True, use_cache=False,
                                            return_dict=True, logits_to_keep=1)
                            context = torch.stack([out.hidden_states[l][0, positions] for l in (8, 16, 24, 32)]).unsqueeze(0)
                            if args.regression and fixed_inputs is None:
                                fixed_inputs = {k: v.detach().cpu().clone() for k, v in replay.items()}
                                fixed_logits = out.logits.detach().float().cpu().clone()
                                fixed_generation = {k: v.detach().cpu().clone() for k, v in inputs.items()}
                                fixed_generation["generated"] = generated.detach().cpu().clone()
                            del out
                    sync()
                    interface_s = time.perf_counter() - stage
                stage = time.perf_counter()
                x = torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0).cuda()
                s = torch.from_numpy(state).unsqueeze(0).cuda()
                with torch.inference_mode():
                    action = policy(x, s, context, mask)[0, 0].clamp(-1, 1)
                sync()
                action_s = time.perf_counter() - stage
                total_s = time.perf_counter() - start
                records.append({"arm": arm, "key": row["key"], "family": row["family"],
                    "agent_seconds": agent_s, "tool_seconds": tool_s, "interface_seconds": interface_s,
                    "subgoal_generation_seconds": subgoal_s,
                    "action_seconds": action_s, "observation_to_action_seconds": total_s,
                    "peak_allocated_bytes_all_resident": torch.cuda.max_memory_allocated(),
                    "action": action.cpu().tolist()})
                if args.regression and arm == "latent" and fixed_inputs is not None and not any(
                        r.get("adapter_step_checked") for r in records):
                    probe = copy.deepcopy(policy).train()
                    opt = torch.optim.AdamW(probe.parameters(), lr=1e-5)
                    opt.zero_grad(set_to_none=True)
                    loss = (probe(x, s, context.detach().clone(), mask)[0, 0] - torch.tensor(expert, device="cuda")).square().mean()
                    loss.backward()
                    grad = sum(float(p.grad.abs().sum()) for p in probe.parameters() if p.grad is not None)
                    opt.step()
                    records[-1]["adapter_step_checked"] = grad > 0 and all(p.grad is None for p in agent.parameters())
                    del probe, opt
            except (ValueError, KeyError) as exc:
                failures.append({"arm": arm, "key": row["key"], "error": str(exc)})
            (args.output / "partial.json").write_text(json.dumps(
                {"records": records, "failures": failures}, indent=2) + "\n")
            print("measured", row["key"], arm, flush=True)
    regression = None
    if args.regression:
        if fixed_inputs is None:
            raise RuntimeError("No valid latent replay for regression")
        fixed = {k: v.cuda() for k, v in fixed_inputs.items()}
        generated = fixed_generation["generated"]
        with torch.inference_mode():
            after_logits = agent(**fixed, use_cache=False, return_dict=True, logits_to_keep=1).logits.float().cpu()
            prompt_inputs = {k: v.cuda() for k, v in fixed_generation.items() if k != "generated"}
            after_generation = agent.generate(**prompt_inputs, max_new_tokens=96, do_sample=False).cpu()
        final_hash = digest_parameters(agent)
        regression = {"parameter_sha256_before": baseline_hash, "parameter_sha256_after": final_hash,
                      "parameters_unchanged": baseline_hash == final_hash,
                      "fixed_logits_max_abs_difference": float((after_logits - fixed_logits).abs().max()),
                      "fixed_tool_generation_identical": bool(torch.equal(after_generation, generated)),
                      "adapter_step_has_gradients_and_no_agent_gradients": any(
                          r.get("adapter_step_checked", False) for r in records)}
    summary = {}
    for arm in policies:
        subset = [r for r in records if r["arm"] == arm]
        metrics = ("agent_seconds", "tool_seconds", "interface_seconds", "subgoal_generation_seconds", "action_seconds",
                   "observation_to_action_seconds")
        summary[arm] = {k: {"n": len(subset), "p50": float(np.percentile([r[k] for r in subset], 50)),
                              "p95": float(np.percentile([r[k] for r in subset], 95))}
                        for k in metrics} if subset else {}
    report = {"seed": args.seed, "summary": summary, "records": records, "failures": failures,
              "regression": regression, "gpu": torch.cuda.get_device_name(0),
              "scope": "In-memory observation to first action, loaded models; excludes camera acquisition and reset. "
                       "subgoal is deterministic and generated uses a second model generation. All models are resident."}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
