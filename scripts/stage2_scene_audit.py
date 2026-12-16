"""Check recorded scene labels and projection conventions against live LIBERO resets."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from libero_runtime import LiberoScene, candidates


def audit(task, demos):
    from robosuite.utils.camera_utils import (get_camera_transform_matrix,
        project_points_from_world_to_camera)
    import mujoco

    manifest = json.loads((demos / "manifest.json").read_text())
    if manifest["task"] != task:
        raise ValueError("Task mismatch")
    records = {(r["initial"], r["descriptor"]): r for r in manifest["records"]}
    scene = LiberoScene(task)
    rows, issues = [], []
    try:
        for initial in sorted({key[0] for key in records}):
            scene.reset(initial)
            sim = scene.env.sim
            mapping = candidates(scene)
            image_hash = hashlib.sha256(np.asarray(scene.image()).tobytes()).hexdigest()
            matrix = get_camera_transform_matrix(sim, "agentview", 128, 128)
            segmentation = sim.render(width=128, height=128, camera_name="agentview", segmentation=True)
            positions = np.stack([scene.position(n) for n in (*mapping.values(), "plate_1")])
            projected = project_points_from_world_to_camera(positions, matrix, 128, 128)
            for j, (descriptor, name) in enumerate(mapping.items()):
                recorded = records.get((initial, descriptor))
                if recorded is None or recorded["target"] != name:
                    issues.append({"initial": initial, "type": "target_mapping", "descriptor": descriptor})
                if recorded and recorded["image_sha256"] != image_hash:
                    issues.append({"initial": initial, "type": "reset_image"})
                model = sim.model
                body_ids = [i for i in range(model.nbody)
                            if (model.body_id2name(i) or "") in (name, name + "_main")
                            or (model.body_id2name(i) or "").startswith(name + "_")]
                descendants = set(body_ids)
                for i in range(model.nbody):
                    if int(model.body_parentid[i]) in descendants and i != 0:
                        descendants.add(i)
                geom_ids = [i for i in range(model.ngeom) if int(model.geom_bodyid[i]) in descendants]
                visible = ((segmentation[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM))
                           & np.isin(segmentation[..., 1], geom_ids))
                pixels = np.argwhere(visible)
                centroid = pixels.mean(axis=0).tolist() if len(pixels) else None
                xy = projected[j].astype(float)
                # The raw render and the observation are rotated by 180 degrees.
                alternatives = {}
                if centroid is not None:
                    raw = np.asarray(centroid)
                    for label, candidate in (("raw", raw), ("rot180", 127 - raw),
                            ("flip_row", np.array([127 - raw[0], raw[1]])),
                            ("flip_col", np.array([raw[0], 127 - raw[1]]))):
                        alternatives[label] = float(np.linalg.norm(candidate - xy))
                rows.append({"initial": initial, "descriptor": descriptor, "target": name,
                    "target_world": positions[j].tolist(), "plate_world": positions[2].tolist(),
                    "distance_to_plate_xy": float(np.linalg.norm(positions[j, :2] - positions[2, :2])),
                    "eef_world": np.asarray(scene.obs["robot0_eef_pos"]).tolist(),
                    "projected_row_col": projected[j].tolist(), "visible_pixels": len(pixels),
                    "raw_segmentation_centroid": centroid, "projection_errors_px": alternatives})
    finally:
        scene.close()
    return {"task": task, "issues": issues, "rows": rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=int, required=True)
    p.add_argument("--demos", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = audit(args.task, args.demos)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    errors = [r["projection_errors_px"] for r in result["rows"] if r["visible_pixels"]]
    print(json.dumps({"task": args.task, "objects": len(result["rows"]),
        "issues": len(result["issues"]), "visible": len(errors),
        "mean_projection_error_px": {k: float(np.mean([x[k] for x in errors]))
            for k in ("raw", "rot180", "flip_row", "flip_col")} if errors else {}}))
    if result["issues"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
