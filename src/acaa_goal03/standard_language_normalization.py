"""Preserve generated task content while standardizing simple LIBERO phrasing.

This post-hoc grammar transformation never receives the reference instruction.
"""
import re

PICK_PLACE = re.compile(r"pick\s+up\s+(.+?)(?:,\s*then|\s+and)\s+place\s+it\s+on\s+(.+)", re.I)
CONFLICT = re.compile(r"\b(not|never|don't|instead|rather than|except)\b", re.I)


def normalize(text):
    if not isinstance(text, str):
        raise ValueError("Expected generated text")
    if CONFLICT.search(text):
        return text
    clean = " ".join(text.strip().split()).rstrip(".!?").strip()
    match = PICK_PLACE.fullmatch(clean)
    if not match:
        return text
    target, destination = (s.lower().strip() for s in match.groups())
    target = re.sub(r"\b(?:that is sitting|sitting|located)\s+(?=(?:between|next to|in|on|near|at|under|behind)\b)", "", target)
    target = re.sub(r"\bon top of\b", "on", target)
    target = re.sub(r"\bin the center of the table\b", "from table center", target)
    return "pick up " + target + " and place it on " + destination
