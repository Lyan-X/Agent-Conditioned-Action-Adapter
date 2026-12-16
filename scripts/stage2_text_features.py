"""Encode the recorded full text with a frozen, text-only pretrained backbone."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from policy_runtime import canonical_text


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--source", nargs="+", required=True, help="name=recorded-context-directory")
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Select one checked idle GPU")
    a.output.mkdir(parents=True, exist_ok=False)
    processor = AutoProcessor.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16,
        local_files_only=True, attn_implementation="sdpa", device_map={"": 0}).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    cache, report = {}, {}
    started = time.perf_counter()
    for spec in a.source:
        name, source = spec.split("=", 1)
        if not name.replace("_", "").isalnum() or name in report:
            raise ValueError("Invalid source name")
        folder = Path(source)
        manifest = json.loads((folder / "manifest.json").read_text())
        vectors = {}
        for row in manifest["records"]:
            text = canonical_text(row)
            key = hashlib.sha256(text.encode()).hexdigest()
            if key not in cache:
                inputs = processor.tokenizer(text, return_tensors="pt", truncation=False).to("cuda:0")
                if inputs.input_ids.shape[1] > 2048:
                    raise ValueError("Text exceeds the preregistered limit")
                with torch.inference_mode():
                    result = model(**inputs, output_hidden_states=True, use_cache=False,
                                   return_dict=True, logits_to_keep=1)
                states = [result.hidden_states[layer][0, -12:].float().mean(0).cpu()
                          for layer in (8, 16, 24, 32)]
                cache[key] = torch.cat(states)
                del result, inputs
            vectors[row["key"]] = cache[key]
        out = a.output / (name + ".pt")
        torch.save(vectors, out)
        report[name] = {"manifest_sha256": digest(folder / "manifest.json"), "rows": len(vectors),
                        "feature_sha256": digest(out)}
        print("encoded", name, len(vectors), flush=True)
    (a.output / "report.json").write_text(json.dumps({"sources": report, "unique_texts": len(cache),
        "layers": [8, 16, 24, 32], "pooling": "mean of last 12 text tokens", "images": False,
        "seconds": time.perf_counter() - started}, indent=2) + "\n")


if __name__ == "__main__":
    main()
