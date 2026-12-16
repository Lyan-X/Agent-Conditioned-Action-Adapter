# Recorded simulator episodes

The clips were selected by scene before test outcomes were examined. They contain actual simulator RGB observations at 10 frames per second, resized from 64 × 64 with nearest-neighbor scaling. Both targets and both interfaces are shown, including failures.

## Task 0 · Full text

- [030_far_tool · success](videos/G14_t0_text/030_far_tool.mp4)
- [030_near_tool · success](videos/G14_t0_text/030_near_tool.mp4)
- [031_far_tool · success](videos/G14_t0_text/031_far_tool.mp4)
- [031_near_tool · success](videos/G14_t0_text/031_near_tool.mp4)

## Task 0 · Latent, four layers

- [030_far_tool · success](videos/G14_t0_latent/030_far_tool.mp4)
- [030_near_tool · success](videos/G14_t0_latent/030_near_tool.mp4)
- [031_far_tool · success](videos/G14_t0_latent/031_far_tool.mp4)
- [031_near_tool · success](videos/G14_t0_latent/031_near_tool.mp4)

## Task 1 · Full text

- [000_far_tool · failure](videos/G14_t1_text/000_far_tool.mp4)
- [000_near_tool · failure](videos/G14_t1_text/000_near_tool.mp4)
- [001_far_tool · failure](videos/G14_t1_text/001_far_tool.mp4)
- [001_near_tool · failure](videos/G14_t1_text/001_near_tool.mp4)

## Task 1 · Latent, four layers

- [000_far_tool · success](videos/G14_t1_latent/000_far_tool.mp4)
- [000_near_tool · failure](videos/G14_t1_latent/000_near_tool.mp4)
- [001_far_tool · failure](videos/G14_t1_latent/001_far_tool.mp4)
- [001_near_tool · failure](videos/G14_t1_latent/001_near_tool.mp4)

## Annotated comparisons

The panels use actual simulator recordings aligned at rollout start. Shorter clips hold their final frame. Tool captions summarize the recorded calls and returns.

[Recorded tool traces](runs/STAGE1_video_tool_traces.json) · [Comparison provenance](runs/STAGE1_video_comparisons.json)

- [Task 0 · scene 30 · text and latent](videos/comparisons/task0_scene030_interfaces.mp4)
- [Task 1 · scene 0 · text and latent](videos/comparisons/task1_scene000_interfaces.mp4)