"""A transparent syntax-only control for generated OpenVLA instructions."""
import re

from acaa_goal03 import context_runtime as runtime

MOVE = re.compile(r"\s*move\s+([^.!?\n]+?)\s+(?:onto|to)\s+the\s+plate[.!]?\s*", re.I)
PICK = re.compile(r"\s*pick\s+up\s+([^.!?\n]+?)\s+and\s+place\s+it\s+on\s+the\s+plate[.!]?\s*", re.I)


def normalize(text):
    """Preserve the generated target verbatim. Leave unsupported text unchanged."""
    if not isinstance(text, str):
        raise ValueError("Expected generated text")
    match = MOVE.fullmatch(text) or PICK.fullmatch(text)
    return "pick up " + match.group(1) + " and place it on the plate" if match else text


def main():
    from acaa_goal03 import verified_development_openvla
    index, replay = runtime.generation_index, runtime.replay
    def normalized_index(*args, **kwargs):
        return normalize(index(*args, **kwargs))
    def normalized_replay(*args, **kwargs):
        if kwargs or len(args) != 16 or args[0] not in ("G", "G+"):
            raise ValueError("Expected a generated-language development replay")
        write = args[-1]
        def labeled(row):
            row["arm"] = "GN" if args[0] == "G" else "GN+"
            write(row)
        return replay(*args[:-1], labeled)
    try:
        runtime.generation_index, runtime.replay = normalized_index, normalized_replay
        verified_development_openvla.main()
    finally:
        runtime.generation_index, runtime.replay = index, replay


if __name__ == "__main__":
    main()
