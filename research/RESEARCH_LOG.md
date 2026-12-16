# Research log

This ledger records substantive research decisions, evidence and limitations. Run identifiers refer to actual executions. Public code revisions are linked through the commit that introduces each entry.

## 2026-12-16 · Concept and prototype

- Question and assumption — Can a continuous policy use contextualized information from a robot-use agent after a real tool return? The information may help when the current image and instruction leave the target ambiguous.
- Method — Separate the frozen agent from a trainable adapter. Compare current-only, complete text, structured and latent interfaces on paired tasks.
- Implementation — Tensor-level cross-attention adapter, context records, registered dispatch and masked action-loss/checkpoint utilities.
- Conditions and result — Eight synthetic CPU tests passed. These tests cover shapes, gradients, masks and checkpoint round-trip. They establish no robot success rate.
- Research judgment — ActMem and Unified-RUA establish substantial overlap with generic latent-to-action approaches. The candidate contribution is a provenance-audited interface comparison.
- Next — Validate a real model/tool return before collecting demonstrations.
- RUN — §P0_20261216_001§, local engineering checks. The public commit containing this entry records the code revision.

## 2026-12-16 · Fast-RUA compatibility gate

- Question — Can the pinned agent execute a real tool call and expose representations after the return is reprocessed?
- Method — Use the Fast-RUA native Python schema and sandbox. A registered read-only dispatcher returns actual LIBERO simulator proprioception. The prompt explicitly requests the tool call.
- Implementation — §scripts/fast_rua_gate.py§ records the generated call, executed result, replay token span, layer indices, tensor shape and resource measurements.
- Conditions — Fast-RUA-4B-SFT revision §80e4eac50d9a9a63e3c828af3ab6b6ec41c4d101§, Transformers 5.5.2, one RTX 4090, BF16, PyTorch fallback. One scene and one call.
- Result — The model generated §print(robot.state())§. The sandbox dispatched the state query and the returned value was replayed. The forward exposed 33 hidden-state entries. Layers 0, 8, 16, 24 and 32 over 193 return-span tokens produced shape [5, 193, 2560].
- Timing — Single replay forward 0.279 seconds, generation 3.594 seconds, model load 6.514 seconds. Peak allocated CUDA memory 10.24 GiB. These are unreplicated gate measurements.
- Failure analysis — Earlier runs exposed an unnecessary harness import dependency and a multimodal message normalization error. Both were corrected before the passing run.
- Judgment — The extraction path works for this prompted state query. It establishes no target-selection or closed-loop result.
- Next — Construct real tool-conditioned and history-conditioned paired demonstrations, then train and evaluate the adapter.
- RUN — §G1_20261216_008§. [Sanitized run report](runs/G1_20261216_008.json). The public commit containing this entry records the code revision.
