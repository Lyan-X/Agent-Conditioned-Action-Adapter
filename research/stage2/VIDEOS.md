# Stage 2 simulation videos

These clips contain actual simulator RGB observations. Frames are sampled every two control steps and encoded at 10 fps. The 64 by 64 observations are enlarged to 256 by 256 with nearest-neighbor scaling. The clips have no generated or interpolated frames.

The first eligible test scene was selected in advance for each task. The Task 0 controller uses the paired final-token readout with seed 7. Task 1 uses the frozen Stage 1 latent policy. Both use the release guard. The clips illustrate individual runs and do not establish aggregate performance.

| Clip | Result | Steps | SHA-256 |
|---|---|---:|---|
| [Task 0, far](videos/task0_scene030_tool_far.mp4) | Success | 111 | d35e15db1ea812299dc4d44870859f3547230e61315b216e3421edfe653f5ecd |
| [Task 0, near](videos/task0_scene030_tool_near.mp4) | Success | 88 | 2c2248420fdae0cc485244de782a81eda966daee724931e785ad8930dd36926b |
| [Task 1, far](videos/task1_scene000_tool_far.mp4) | Success | 110 | f1db16cf3eae72b8c8ee6797ab093bfe60a5c118bbd15b1a778ad39bcf18d788 |
| [Task 1, near](videos/task1_scene000_tool_near.mp4) | Failure | 180 | 6df958f06c8fb2e2ee78bcf91c6b9e927e1d338575828c6bff0ce6fc4160479a |

The corresponding policy and scene results are recorded in the [execution diagnostics](runs/stage2_execution_diagnostic_summary_001.json). The video-specific runs use the first eligible tool-context pair, with the same initial scene and target assignments.
