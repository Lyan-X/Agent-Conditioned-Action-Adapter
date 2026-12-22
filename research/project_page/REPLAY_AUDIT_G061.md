# Goal 06.1 · Public replay audit

Audit date · 2026-12-22 UTC

## Published Stage 2 media

The original Task 0 clip used the paired final-token readout with seed 7. The original Task 1 clip used the frozen Stage 1 latent policy. Both used the shared waypoint controller and release guard. The previous website description of both clips as four-layer tool context was incorrect. The original files and their SHA-256 values are preserved.

| Clip | Original SHA-256 | Supplementary render |
|---|---|---|
| Task 0 near, tool | `2c2248420fdae0cc485244de782a81eda966daee724931e785ad8930dd36926b` | [512 × 512](../../docs/assets/videos/stage2-task0-hd.mp4) |
| Task 1 near, tool | `6df958f06c8fb2e2ee78bcf91c6b9e927e1d338575828c6bff0ce6fc4160479a` | [512 × 512](../../docs/assets/videos/stage2-task1-hd.mp4) |

The frozen-policy CPU reproductions used the recorded source, checkpoint, demo and context fingerprints. The policy continued to receive 64 × 64 observations. A separate 512 × 512 camera render was sampled every two simulation steps and encoded at 10 Hz. This is a supplementary reproduction, and the high-resolution camera was not a policy input.

| Check | Task 0 near | Task 1 near |
|---|---:|---:|
| Sampled frames | 45 | 91 |
| Mean decoded 64-pixel RGB absolute difference, 0–255 | 1.477 | 1.636 |
| 95th percentile of per-frame difference | 1.574 | 1.744 |
| Maximum first-action difference | 0 | 0.00000256 |
| Recorded episode outcome and length agree | Yes | Yes |

The comparisons use decoded, lossy original video and the reproduced policy observations. The original full action and simulator-state sequences were unavailable. Agreement in the reported fields and close observations cannot establish exact trajectory identity. The Task 0 far reproduction diverged from the original after a different first action, with 100 versus 111 steps. It is excluded from the published supplementary clips. Task 1 far also differed in first-lift timing and was excluded.

[Task 0 key frames](../../docs/assets/images/stage2-task0-comparison.png) · [Task 1 key frames](../../docs/assets/images/stage2-task1-comparison.png) · [Original source description](../stage2/VIDEOS.md) · [Media manifest](MEDIA_MANIFEST.json)

## Other media

The eight Goal 05 videos replay scripted expert demonstrations at 512 × 512 and 20 Hz. The manifest records initial-state and trajectory checks. They are feasibility evidence and do not represent learned policy rollouts. The drawer video is a selected 256 × 256 development demonstration, excluded from the study statistics. Its source records did not provide a complete action or state sequence suitable for verified high-resolution replay. It remains at its original resolution.

The failure figure uses the public `noguard/t1_stage1_latent` tool pair at initial index 0 in [recorded execution traces](../stage2/runs/stage2_execution_traces_001.jsonl.gz). It plots world XY positions and the recorded failure categories. This no-guard example differs from the guarded videos above. Generate the figure with `python scripts/render_portal_trace.py` from the repository root.
