"""Stage 2 simulator service with evaluation-only geometry and outcome metrics."""
import argparse
import base64
import contextlib
import json
import sys

from libero_runtime import LiberoScene
from stage2_spatial import BOWLS, PLATE


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=int, required=True)
    a = p.parse_args()
    protocol = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        from robosuite.utils.camera_utils import get_camera_transform_matrix
        scene = LiberoScene(a.task)
    target = None
    def observation(include_geometry=False):
        image, state = scene.observation()
        positions = {n: scene.position(n).tolist() for n in BOWLS}
        plate = scene.position(PLATE).tolist()
        result = {"image": base64.b64encode(image.tobytes()).decode(), "state": state.tolist(),
                  "evaluation_positions": positions, "evaluation_plate": plate}
        if target:
            result["outcome"] = scene.evaluate(target)
        if include_geometry:
            result["evaluation_camera"] = get_camera_transform_matrix(scene.env.sim, "agentview", 128, 128).tolist()
        return result
    try:
        for line in sys.stdin:
            try:
                command = json.loads(line)
                with contextlib.redirect_stdout(sys.stderr):
                    if command["op"] == "reset":
                        target = command["target"]
                        if target not in BOWLS:
                            raise ValueError("Invalid scoring target")
                        scene.reset(command["initial"])
                        result = observation(True)
                    elif command["op"] == "step":
                        for action in command["actions"]:
                            scene.step(action)
                        result = observation()
                    elif command["op"] == "close":
                        protocol.write('{"ok":true}\n')
                        protocol.flush()
                        break
                    else:
                        raise ValueError("Unknown operation")
                protocol.write(json.dumps(result) + "\n")
            except Exception as exc:
                protocol.write(json.dumps({"error": type(exc).__name__ + ": " + str(exc)}) + "\n")
            protocol.flush()
    finally:
        with contextlib.redirect_stdout(sys.stderr):
            scene.close()


if __name__ == "__main__":
    main()
