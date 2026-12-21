# OpenVLA-OFT integration handoff

## Verified interface

The pinned joint checkpoint and upstream source revisions are listed in [the model lock](openvla_model_lock.json) and [the bridge](../../src/acaa_goal03/openvla_bridge.py). The [runtime audit](OFT_RUNTIME_INTERFACE_001.json) records tensor metadata from a real inference. The model was in evaluation mode and no optimizer steps were taken.

| Boundary | Observed representation |
|---|---|
| Simulator input | Third-person and wrist RGB images, end-effector position, quaternion and two gripper positions |
| Policy observation | `full_image`, `wrist_image`, and an 8-value `state` with position, axis-angle orientation and gripper positions |
| Vision backbone | [1, 12, 224, 224] input and [1, 512, 2176] output for the audited two-camera observation |
| Vision projector | [1, 512, 2176] to [1, 512, 4096] |
| Proprioception projector | [1, 8] to [1, 4096] |
| Language model | [1, 601, 4096] input and final hidden states in the audited prompt |
| Action queries and head | [1, 56, 4096] query features to [1, 8, 7] continuous actions |

The prompt length changes with the text. The image channels in the fused tensor include the backbone's image processing branches. The runtime audit records bfloat16 tensors. The simulator images are rotated 180 degrees before resizing through the official preprocessing functions.

## Action conversion

The official action path builds a prompt from the task text, processes both cameras, normalizes proprioception using the checkpoint statistics and calls the action prediction interface. The checkpoint's dataset key selects the corresponding unnormalization statistics. The official evaluation code converts the gripper to the environment's binary convention and reverses its sign for OpenVLA. The bridge calls those upstream functions and executes each eight-action chunk in order before requesting another prediction.

The action vector contains three translation components, three rotation components and a gripper command. Preserve the upstream scaling and gripper conversion. Do not apply unnormalization twice. The native B0 and integrated B1 traces matched on all 20 tested Spatial pairs.

## Integration points

- [Bridge](../../src/acaa_goal03/openvla_bridge.py) owns checkpoint verification, preprocessing, model invocation and the thin execution loop.
- [Context replay](../../src/acaa_goal03/context_runtime.py) validates the scene and generation provenance and evaluates exclusive goals.
- [Fast-RUA interface](../../src/acaa_goal03/fast_rua.py) records the actual generated text and dispatched tool calls.
- [Standard replay](../../src/acaa_goal03/standard_replay.py) checks captured observations and supports a post-hoc language format control.

Candidate interfaces for later Residual work include the text embeddings before fusion, the fused language-model inputs, and action-query features before the action head. Their shapes are observed above. These are integration candidates. This study did not train or evaluate hidden-state injection.

## Parameter handling

The audited backbone, action head and proprioception projector contain 7,541,237,184, 151,117,831 and 16,818,176 parameters. The audit found their `requires_grad` flags enabled while the modules were in evaluation mode. Inference used no optimizer steps. A training implementation should explicitly freeze any intended base parameters and verify the trainable parameter list before optimization.

## Reproduction boundaries

Use the pinned source and checkpoint lock, an isolated environment and fresh output paths. Verify the live storage budget and idle GPU with the guarded entry points. The report's raw and normalized runs share observations and generated text. Reproduction of the selected [video](DEMO_VIDEO_001.json) uses the pinned drawer capture and S2 stream with the [demo entry](../../src/acaa_goal03/demo_video.py). The video is a selected simulator replay and carries no independent success-rate evidence.
