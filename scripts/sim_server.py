"""JSON-lines simulator service. Only RGB/proprioception reach the policy."""
import argparse
import base64
import contextlib
import json
import sys
import numpy as np
from libero_runtime import LiberoScene


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=int, default=0)
    args = parser.parse_args()
    protocol = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        scene = LiberoScene(args.task)
    def observation():
        image, state = scene.observation()
        positions = {name: scene.position(name).tolist() for name in
                     ("akita_black_bowl_1", "akita_black_bowl_2")}
        return {"image": base64.b64encode(image.tobytes()).decode(), "state": state.tolist(),
                "evaluation_positions": positions}
    try:
        for line in sys.stdin:
            try:
                command = json.loads(line)
                with contextlib.redirect_stdout(sys.stderr):
                    op = command["op"]
                    if op == "reset":
                        scene.reset(command["initial"])
                        result = observation()
                    elif op == "step":
                        for action in command["actions"]:
                            scene.step(action)
                        result = observation()
                    elif op == "evaluate":
                        result = scene.evaluate(command["target"])
                    elif op == "close":
                        protocol.write('{"ok":true}\n')
                        protocol.flush()
                        break
                    else:
                        raise ValueError(op)
                protocol.write(json.dumps(result) + "\n")
            except Exception as exc:
                protocol.write(json.dumps({"error": type(exc).__name__ + ": " + str(exc)}) + "\n")
            protocol.flush()
    finally:
        with contextlib.redirect_stdout(sys.stderr):
            scene.close()


if __name__ == "__main__":
    main()
