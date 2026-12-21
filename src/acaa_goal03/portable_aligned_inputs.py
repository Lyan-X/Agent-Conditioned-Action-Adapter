"""Read exact historical aligned PNGs for portable, offline evidence checks.

The PNG codec can produce different compressed bytes across platforms. The
recorded PNGs are retained here with their original protocol hashes.
"""
import base64
import io
import json

from acaa_goal03.paired_aligned_processor import BASE, PLAN, PROTOCOL, ROOT, RUN, legacy
from acaa_goal03.paired_context_common import FAMILIES, SEEDS, SKILLS, context_fixture, sha
from acaa_goal03.paired_context_s2_aligned import make_plan, validate_bundle, verify_code

FRAMES = BASE + "figures/paired_aligned_frames_001/"


def compare_plans(locked, regenerated):
    # Only the encoder's compressed output may vary. All source and RGB
    # identities, code hashes, and other protocol fields must remain identical.
    a = {k: v for k, v in locked.items() if k != "frames"}
    b = {k: v for k, v in regenerated.items() if k != "frames"}
    if a != b or len(locked["frames"]) != len(regenerated["frames"]):
        raise ValueError("Aligned plan metadata changed")
    for a, b in zip(locked["frames"], regenerated["frames"]):
        if ({k: v for k, v in a.items() if k != "aligned_png_sha256"} !=
                {k: v for k, v in b.items() if k != "aligned_png_sha256"}):
            raise ValueError("Aligned frame pixels or source changed")


def locked_frames(root=ROOT):
    raw = (root / PLAN).read_bytes()
    plan = json.loads(raw)
    processor_protocol = json.loads((root / PROTOCOL).read_bytes())
    if sha(raw) != processor_protocol["data_sha256"][PLAN]:
        raise ValueError("Historical plan hash changed")
    verify_code(plan, root)
    regenerated, _ = make_plan(root)
    compare_plans(plan, regenerated)
    frames = []
    for meta in plan["frames"]:
        name = f'{meta["skill"]}_{meta["seed"]}.png'
        png = (root / FRAMES / name).read_bytes()
        if sha(png) != meta["aligned_png_sha256"]:
            raise ValueError("Historical PNG hash changed")
        frames.append({**meta, "png": base64.b64encode(png).decode("ascii")})
    # Also decode each saved PNG and check its RGB identity.
    return validate_bundle(plan, {"protocol_sha256": sha(raw), "frames": frames}, raw)


def build_inputs(root=ROOT):
    verified = locked_frames(root)
    controls = legacy.read_json(root / legacy.CONTROLS)["records"]
    controls = {tuple(r[k] for k in ("skill", "seed", "family", "variant")): r for r in controls}
    rows = legacy.read_rows(root / RUN)
    generated = {tuple(r[k] for k in ("skill", "seed", "family", "variant", "arm")): r
                 for r in rows[1:]}
    expected = {(s, n, f, v) for s in SKILLS for n in SEEDS for f in FAMILIES for v in (0, 1)}
    if (set(controls) != expected or len(controls) != 72 or len(generated) != len(rows) - 1
            or set(generated) != {(*k, a) for k in expected for a in ("G", "G+")}):
        raise ValueError("Invalid aligned input membership")
    images = {k: io.BytesIO(base64.b64decode(v["png"], validate=True)) for k, v in verified.items()}
    result = []
    for key in sorted(expected):
        skill, seed, family, variant = key
        _, reference, tools = context_fixture(skill, family, variant, seed)
        control, frame = controls[key], verified[skill, seed]
        if control["F"] != reference or control["T"] != reference or control["tool_trace"] != tools:
            raise ValueError("Control mismatch")
        for arm in ("U", "F", "T", "C", "G", "G+"):
            if arm in ("G", "G+"):
                row = generated[(*key, arm)]
                if (row["reference"] != reference or row["legal_lookups"] != tools
                        or row["image_sha256"] != frame["image_sha256"]):
                    raise ValueError("Generated context mismatch")
                text = row["final_text"] if row["status"] == "completed" else ""
            else:
                text = control[arm]
            result.append(dict(skill=skill, seed=seed, family=family, variant=variant, arm=arm,
                               text=text, image=images[skill, seed], image_sha256=frame["image_sha256"]))
    return result
