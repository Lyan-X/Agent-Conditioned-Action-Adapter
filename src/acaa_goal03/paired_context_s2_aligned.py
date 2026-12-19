"""Prepare and run a separately registered S2 comparison with OFT-oriented frames."""
import argparse
import base64
import io
import json
from pathlib import Path
import sys

from acaa_goal03.fast_rua import MODEL_REVISION, MODEL_SHA256
from acaa_goal03.paired_context_common import SEEDS, SKILLS, sha
from acaa_goal03.paired_view_alignment import BASE, CAPTURE, ROOT
from acaa_goal03.verify_paired_view import verify as verify_views

CODE = ("src/acaa_goal03/paired_context_s2_aligned.py", "src/acaa_goal03/paired_context_s2.py",
        "src/acaa_goal03/fast_rua.py", "src/acaa_goal03/skill_contexts.py",
        "src/acaa_goal03/paired_context_common.py", "src/acaa_goal03/openvla_bridge.py",
        "src/acaa_goal03/verify_paired_view.py")
DATA = (CAPTURE + "/capture.jsonl", BASE + "PAIRED_VIEW_PROTOCOL_001.json",
        BASE + "PAIRED_VIEW_RESULTS_001.json", BASE + "runs/g03_20261219_paired_view_001.jsonl",
        BASE + "runs/g03_20261219_paired_context_s2_001.jsonl")


def make_plan(root=ROOT):
    from PIL import Image, __version__ as pillow_version
    rows, _ = verify_views(root)
    views = {(r["skill"], r["seed"], r["variant"]): r for r in rows}
    cap = [json.loads(s) for s in (root / CAPTURE / "capture.jsonl").read_text(
        encoding="utf-8").splitlines()]
    captures = {(r["skill"], r["seed"]): r for r in cap[1:]}
    manifest, frames = [], []
    for skill in SKILLS:
        for seed in SEEDS:
            a, b = (views[skill, seed, v] for v in (0, 1))
            if not all(r["status"] == "completed" and r["capture_reproduced"] and
                       r["official_primary_equals_horizontal_flip_of_saved"] for r in (a, b)):
                raise ValueError("Unverified view alignment")
            if a["official_primary_sha256"] != b["official_primary_sha256"]:
                raise ValueError("Paired official views differ")
            v = captures[skill, seed]["variants"][0]
            name = f"{skill}_{seed}_v0.png"
            if v["image_file"] != name:
                raise ValueError("Unexpected image name")
            raw = (root / CAPTURE / name).read_bytes()
            if sha(raw) != v["image_sha256"]:
                raise ValueError("Source PNG changed")
            with Image.open(io.BytesIO(raw)) as image:
                image = image.convert("RGB")
                if image.size != (256, 256) or sha(image.tobytes()) != a["saved_primary_sha256"]:
                    raise ValueError("Source RGB changed")
                aligned = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                rgb_sha = sha(aligned.tobytes())
                if rgb_sha != a["official_primary_sha256"]:
                    raise ValueError("Aligned RGB differs from official simulation")
                stream = io.BytesIO()
                aligned.save(stream, format="PNG")
            png = stream.getvalue()
            meta = {"skill": skill, "seed": seed, "source_png_sha256": sha(raw),
                    "source_rgb_sha256": a["saved_primary_sha256"],
                    "aligned_rgb_sha256": rgb_sha, "aligned_png_sha256": sha(png)}
            manifest.append(meta)
            frames.append({**meta, "png": base64.b64encode(png).decode("ascii")})
    plan = {
        "schema": 1, "scope": "Exploratory matched S2 orientation follow-up",
        "model_revision": MODEL_REVISION, "model_sha256": MODEL_SHA256,
        "pillow_version": pillow_version, "planned_generations": 144,
        "groups": ["G", "G+"], "skills": list(SKILLS), "seeds": list(SEEDS),
        "frame_transform": "Horizontal flip of saved S2 RGB, verified against official OFT raw RGB",
        "code_sha256_lf": {p: sha((root / p).read_text(encoding="utf-8-sig").encode()) for p in CODE},
        "data_sha256": {p: sha((root / p).read_bytes()) for p in DATA},
        "frames": manifest,
        "comparison": "Same cases, prompts, model, tools and greedy decoding as original paired S2 run",
        "limits": ["No S1 rollout or causal claim about previous errors",
                   "Shared development seeds and templates; no locked evaluation"],
    }
    return plan, frames


def validate_bundle(plan, bundle, protocol_bytes):
    from PIL import Image
    if bundle["protocol_sha256"] != sha(protocol_bytes):
        raise ValueError("Bundle protocol mismatch")
    expected = {(r["skill"], r["seed"]): r for r in plan["frames"]}
    actual = {}
    for row in bundle["frames"]:
        key = row["skill"], row["seed"]
        if key not in expected or key in actual:
            raise ValueError("Unexpected or duplicate frame")
        meta = {k: v for k, v in row.items() if k != "png"}
        if meta != expected[key]:
            raise ValueError("Frame metadata mismatch")
        raw = base64.b64decode(row["png"], validate=True)
        if sha(raw) != meta["aligned_png_sha256"]:
            raise ValueError("Aligned PNG mismatch")
        with Image.open(io.BytesIO(raw)) as image:
            image = image.convert("RGB")
            if image.size != (256, 256) or sha(image.tobytes()) != meta["aligned_rgb_sha256"]:
                raise ValueError("Aligned RGB mismatch")
        actual[key] = {"png": row["png"], "image_sha256": sha(raw)}
    if set(actual) != set(expected):
        raise ValueError("Incomplete bundle")
    return actual


def verify_code(plan, root=ROOT):
    if (plan["schema"] != 1 or plan["model_revision"] != MODEL_REVISION or
            plan["model_sha256"] != MODEL_SHA256 or set(plan["code_sha256_lf"]) != set(CODE)):
        raise ValueError("Unexpected protocol or model")
    if any(sha((root / p).read_text(encoding="utf-8-sig").encode()) != plan["code_sha256_lf"][p]
           for p in CODE):
        raise ValueError("Source identity changed")
    keys = [(r["skill"], r["seed"]) for r in plan["frames"]]
    if len(keys) != len(set(keys)) or set(keys) != {(s, n) for s in SKILLS for n in SEEDS}:
        raise ValueError("Unexpected protocol frames")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", help="Write a new protocol from verified view evidence")
    parser.add_argument("--protocol")
    parser.add_argument("--export-bundle", help="Write a fresh local frame bundle")
    parser.add_argument("--bundle", help="Previously exported frame bundle")
    parser.add_argument("--check-only", action="store_true")
    args, rest = parser.parse_known_args()
    if args.prepare:
        if args.protocol or args.export_bundle or args.bundle or args.check_only or rest:
            parser.error("--prepare cannot be combined with execution")
        plan, _ = make_plan()
        with Path(args.prepare).open("x", encoding="utf-8", newline="\n") as out:
            json.dump(plan, out, indent=2, sort_keys=True)
            out.write("\n")
        return
    if not args.protocol:
        parser.error("--protocol is required")
    protocol_bytes = Path(args.protocol).read_bytes()
    plan = json.loads(protocol_bytes)
    verify_code(plan)
    if args.export_bundle or args.check_only:
        if args.bundle or rest or (args.export_bundle and args.check_only):
            parser.error("Local checks cannot be combined with execution")
        reproduced, frames = make_plan()
        if reproduced != plan:
            raise ValueError("Protocol, source, or aligned frame identity changed")
        bundle = {"protocol_sha256": sha(protocol_bytes), "frames": frames}
        validate_bundle(plan, bundle, protocol_bytes)
        if args.export_bundle:
            with Path(args.export_bundle).open("x", encoding="utf-8", newline="\n") as out:
                json.dump(bundle, out, separators=(",", ":"))
                out.write("\n")
        else:
            print("Verified 12 OFT-aligned development frames")
        return
    if not args.bundle or "--execute" not in rest:
        parser.error("Execution requires --bundle, --execute and the original S2 resource arguments")
    bundle = json.loads(Path(args.bundle).read_text(encoding="utf-8"))
    verified = validate_bundle(plan, bundle, protocol_bytes)
    from acaa_goal03 import paired_context_s2
    paired_context_s2.CAPTURE_DATA = verified
    paired_context_s2.PROTOCOL_SHA256 = sha(protocol_bytes)
    sys.argv = [sys.argv[0], *rest]
    # The original runner retains its shared-storage and single-GPU preflight.
    paired_context_s2.main()


if __name__ == "__main__":
    main()
