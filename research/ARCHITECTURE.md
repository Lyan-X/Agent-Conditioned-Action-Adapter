# ACAA Architecture

## Runtime graph

User goal + prior observations
→ real Agent Harness
→ actual tool call → Tool/Environment
← actual tool return
→ exact pinned chat template and image processor
→ input token IDs, image patches/crops, masks and provenance spans
→ Agent backbone forward pass
→ original text/tool policy path remains available
→ selected contextualized states Z[time, layer, token, dim]
→ trainable ACAA adapter, alongside current robot image and state
→ H × d continuous actions
→ existing LIBERO controller

## Tensor and state contract

- External context C_t: harness-held user, observation, reasoning, tool-call and tool-return records. Not identical to model states.
- Model inputs X_t: exact token IDs, image tensors/crops and masks. The genuine tool result must be appended and included before claiming its representation is contextualized.
- Backbone states Z_t^ell: actual selected transformer layer outputs; record layer numbering, shape/dtype, attention masks and spans.
- KV cache: optional inference optimization if supported; not external memory and not the hidden-state tensor.
- Adapter latents U_t: projected/cross-attended representation plus provenance of contributing features.
- Action output Ahat_t ∈ R^(B×H×d_a). The initial LIBERO design uses H=8 and d_a=7. The audited simulator controller accepts seven normalized values at 20 Hz.

## Candidate adapter

Project selected layer states to modest width, add layer/source embeddings, concatenate current-view features, condition H learned action queries on robot state and cross-attend over the memory. A residual head predicts a continuous chunk. Initial frozen-backbone arm trains only adapter parameters φ; last-layer MLP and last-layer cross-attention are planned baselines.

The adapter cannot consume only a text-subgoal embedding and be called a direct agent-representation bridge.

## Original path

Keep the original language/tool route available. Validate model hashes, fixed-input outputs, tool schema and execution after attaching the sidecar. If action inference bypasses full agent prefill, identify it as a different route and do not compare its latency to full-agent latency.


## Compatibility evidence

The Fast-RUA gate captured layers 0, 8, 16, 24 and 32 over the executed tool-return span. The resulting tensor has shape [5, 193, 2560] for the single recorded trial. See [the run report](runs/G1_20261216_008.json). The state vector for the scripted simulator work contains end-effector position, quaternion and two gripper positions. The current policy uses a learned RGB encoder and a waypoint head. See [the controller note](WAYPOINT_CONTROLLER.md) and [training evidence](runs/G7_20261216_001_training.json).
