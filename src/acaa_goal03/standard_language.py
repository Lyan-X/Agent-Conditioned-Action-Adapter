"""Selective standard-task state access and capture validation.

The pinned LIBERO archive stores all 50 states in one NumPy pickle.
Read only the first two rows of the payload and never execute the pickle.
"""
from dataclasses import dataclass
import hashlib
import re
import struct
import zipfile

from .context_runtime import canonical_json_hash
from .openvla_bridge import LIBERO_COMMIT

HEADER_SHA256 = "b1cfbea0bc3e2ac79dfefa0ef4dc37ed13680560afb936492a4bf383d12db70b"
STANDARD_KEYS = tuple((task, state) for task in range(10) for state in (0, 1))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_standard_pair(path):
    """Decode the authorized first two rows without unpickling other rows."""
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo("archive/data.pkl")
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError("Expected uncompressed pinned state archive")
        with archive.open(info) as stream:
            header = stream.read(188)
            if digest(header) != HEADER_SHA256:
                raise ValueError("Unrecognized state header")
            marker = stream.read(5)
            if len(marker) != 5 or marker[0:1] != b"X":
                raise ValueError("Expected Latin-1 encoded NumPy payload")
            length = struct.unpack("<I", marker[1:])[0]
            if not 50 * 92 * 8 <= length <= 2 * 50 * 92 * 8:
                raise ValueError("Unexpected state payload size")
            # The protocol encodes each original byte as a UTF-8 Latin-1 character.
            result = bytearray()
            while len(result) < 2 * 92 * 8:
                b = stream.read(1)
                if not b:
                    raise ValueError("Truncated state payload")
                n = b[0]
                if n < 128:
                    result.append(n)
                elif n in (0xC2, 0xC3):
                    tail = stream.read(1)
                    if len(tail) != 1 or not 0x80 <= tail[0] <= 0xBF:
                        raise ValueError("Invalid Latin-1 continuation")
                    result.append(((n & 0x1F) << 6) | (tail[0] & 0x3F))
                else:
                    raise ValueError("Invalid Latin-1 byte")
    import numpy as np
    return np.frombuffer(bytes(result), dtype="<f8").reshape(2, 92).copy()


@dataclass(frozen=True)
class StandardCase:
    task: int
    state: int
    instruction: str
    family = "standard"
    history = ()

    @property
    def layout(self):
        return "libero_spatial_t%d_s%d" % (self.task, self.state)

    @property
    def variant(self):
        return self.state

    @property
    def key(self):
        return "standard:" + self.layout + ":" + str(self.state)

    @property
    def expected_target(self):
        # The generic generator requires a lexical screen. This is not a score.
        return self.instruction

    def tools(self):
        return ()

    def dispatch(self, name, arguments):
        raise ValueError("No task tools in standard regression")


def validate_capture(manifest):
    if (manifest.get("schema") != "goal03-standard-capture-v1"
            or manifest.get("libero_commit") != LIBERO_COMMIT
            or manifest.get("suite") != "libero_spatial"
            or manifest.get("stabilization_steps") != 10
            or manifest.get("orientation") != "rotate180"):
        raise ValueError("Unexpected standard capture provenance")
    records = manifest.get("records", [])
    keys = [(r["task_id"], r["state_id"]) for r in records]
    if len(keys) != 20 or set(keys) != set(STANDARD_KEYS):
        raise ValueError("Capture must contain exactly the 20 registered states")
    for row in records:
        name = "t%d_s%d.png" % (row["task_id"], row["state_id"])
        if row.get("file") != name or not isinstance(row.get("instruction"), str) or not row["instruction"].strip():
            raise ValueError("Invalid capture filename or instruction")
        for field in ("initial_state_sha256", "rgb_sha256", "image_sha256", "bddl_sha256"):
            if not re.fullmatch(r"[0-9a-f]{64}", row.get(field, "")):
                raise ValueError("Invalid capture fingerprint: " + field)
    return {(r["task_id"], r["state_id"]): r for r in records}


def case_for(row):
    return StandardCase(row["task_id"], row["state_id"], row["instruction"])


def index_generations(records, manifest):
    capture = validate_capture(manifest)
    manifest_hash = canonical_json_hash(manifest)
    result = {}
    for row in records:
        if row.get("record_type") != "generation":
            continue
        key = (row.get("task_id"), row.get("state_id"))
        if key not in capture or key in result or row.get("arm") != "G":
            raise ValueError("Unexpected or duplicate standard generation")
        expected = capture[key]
        if (row.get("capture_sha256") != manifest_hash or row.get("case") != case_for(expected).key
                or row.get("image_sha256") != expected["image_sha256"]
                or row.get("initial_state_sha256") != expected["initial_state_sha256"]):
            raise ValueError("Generation does not match its capture")
        result[key] = row
    if set(result) != set(STANDARD_KEYS):
        raise ValueError("Incomplete standard generations")
    return result
