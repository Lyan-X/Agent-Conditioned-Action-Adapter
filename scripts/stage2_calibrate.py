"""Verify a fixed camera calibration against the live simulator audit."""
import argparse
import json
from pathlib import Path

import numpy as np

from libero_runtime import LiberoScene
from stage2_spatial import project_pixels, unproject_pixels


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene-reports", nargs="+", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    from robosuite.utils.camera_utils import get_camera_transform_matrix
    matrices = []
    for task, initial in ((0, 0), (0, 30), (1, 0)):
        scene = LiberoScene(task)
        try:
            scene.reset(initial)
            matrices.append(get_camera_transform_matrix(scene.env.sim, "agentview", 128, 128))
        finally:
            scene.close()
    matrix = matrices[0]
    camera_error = max(float(np.max(np.abs(m - matrix))) for m in matrices)
    errors, roundtrip = [], []
    for path in a.scene_reports:
        for row in json.loads(path.read_text())["rows"]:
            point = np.asarray([row["target_world"]])
            pix = project_pixels(point, matrix)
            canonical = np.array([63.25 - row["projected_row_col"][1] * 0.5,
                                  row["projected_row_col"][0] * 0.5 - 0.25])
            errors.append(float(np.linalg.norm(pix[0] - canonical)))
            roundtrip.append(float(np.linalg.norm(unproject_pixels(pix, matrix, point[0, 2]) - point)))
    result = {"matrix": matrix.tolist(), "max_camera_matrix_difference": camera_error,
              "max_rounded_projection_error_px_64": max(errors),
              "max_roundtrip_error_m": max(roundtrip), "audited_objects": len(errors),
              "camera": "agentview", "observation_size": 64}
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "matrix"}))
    if camera_error > 1e-5 or max(errors) > 0.5 or max(roundtrip) > 1e-6:
        raise SystemExit("Fixed-camera projection contract failed")


if __name__ == "__main__":
    main()
