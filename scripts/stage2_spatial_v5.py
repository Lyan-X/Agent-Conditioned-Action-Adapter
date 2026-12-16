"""Recheck smaller translations after the fixed-budget expert transfer failures."""
from functools import partial
import json
from pathlib import Path
import sys

import stage2_spatial as base
import stage2_spatial_v4 as spatial
from libero_runtime import expert_rollout
from stage2_spatial_v4 import transform

# These offsets were selected from physical reachability considerations.
spatial.OFFSETS["translate"] = [(-0.03, -0.04), (-0.04, -0.02), (0, -0.05),
                                (0.03, -0.04), (-0.04, 0.02), (0.02, 0.02)]


if __name__ == "__main__":
    base.expert_rollout = partial(expert_rollout, max_steps=300)
    spatial.main()
    output = Path(sys.argv[sys.argv.index("--output") + 1])
    for folder in output.iterdir():
        path = folder / "manifest.json"
        data = json.loads(path.read_text())
        data["expert_max_steps"] = 300
        data["translation_offsets"] = spatial.OFFSETS["translate"]
        path.write_text(json.dumps(data, indent=2) + "\n")
