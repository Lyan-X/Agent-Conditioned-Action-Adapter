# Stage 1 methods

This note documents the implemented comparison. The [protocol](EXPERIMENT_PROTOCOL.md) records the original plan and subsequent changes. The [benchmark specification](BENCHMARK.md) describes scene splits. The [research log](RESEARCH_LOG.md) records diagnostic decisions and failures.

## Agent handoff

The Fast-RUA-4B-SFT checkpoint and its processor are pinned in the [backbone note](BACKBONE_SELECTION.md). The agent receives an image and a prompt that asks it to call a registered tool. The harness parses the generated call, dispatches it to a controlled implementation and appends the actual result. In the history condition, a later instruction refers to the previously inspected bowl. The model is prompted to make the call. Autonomous tool discovery is outside this study.

Let \(C_t\) be the harness record, \(I_t\) the current image, and \(T_\theta\) the pinned processor and chat template. The model input is \(X_t=T_\theta(I_t,C_t)\). The frozen forward pass yields \(Z^\ell_t=F^\ell_\theta(X_t)\). The policy receives states at layers 8, 16, 24 and 32 for the tool-return span and the final 12 prompt positions, with overlapping positions deduplicated. The model has hidden width 2,560. A batch of selected states has shape \(B\times L\times S\times 2560\), with padding masked. The layer-32 ablation uses one layer. External records enter these states only when encoded in the actual input. A KV cache is a separate inference object. Extraction here replays the full input without a cache.

The captured context is held fixed throughout each rollout. No further agent reasoning is measured during control. The registered tools use the controlled scene catalog to return the assigned or inspected descriptor. The [tool trace](TOOL_TRACE.md) shows actual calls and returns.

## Action policy

The policy receives a 64 by 64 RGB image and 11 state values. Nine are end-effector position, quaternion and gripper positions. The remaining values encode the preceding gripper command and its capped duration. A convolutional encoder yields 64 visual tokens of width 128. The adapter projects the selected context states to width 128, adds layer embeddings and concatenates the visual tokens. Eight learned queries are conditioned on the normalized state. A two-layer, four-head Transformer decoder and a head predict eight Cartesian goals and gripper logits.

For goal \(g_h\) and position \(p_h\), the common servo uses \(a_h^{xyz}=\mathrm{clip}((g_h-p_h)/0.05,-1,1)\). Rotation commands are zero. The gripper command is bounded by a hyperbolic tangent. The rollout executes one action and replans. The waypoint formulation was introduced after the direct action-chunk pilot failed.

Training reconstructs constant expert goals from unsaturated translation coordinates and proprioception within each scripted phase. The loss is masked normalized goal mean squared error plus 0.15 times binary gripper cross-entropy. The expert uses simulator object poses, which never enter the policy. All policies use the same demonstrations, splits, controller and training budget. The learned input encoders and parameter counts differ.

## Comparison

Current-only receives no agent context. The rendered subgoal is a deterministic sentence based on the observed descriptor. Full text preserves the interaction record. The structured arm receives the descriptor as a two-value field. The latent arm receives the selected model states. A supplementary generated-subgoal arm uses the frozen model to produce a plain-text sentence after the actual return. Its outputs are retained without filtering. The textual encoders are learned from scratch.

Each scene pair fixes initial pixels, robot state and current instruction while changing the correct bowl. The tool family varies an assignment lookup. The history family varies an earlier inspection. Both families reuse expert trajectories. Task 0 has 24 training, six validation and 20 test scenes. Task 1 is held out from training. Four of its 48 expert attempts failed, leaving 20 complete pairs from 24 prespecified scenes. The first two task-1 scenes were inspected for expert feasibility. A task-0 pilot informed controller redesign, so task-0 test estimates are exploratory.

The training recipe uses seed 7, 60 epochs, batch size 64, stride four, AdamW with learning rate 0.0003 and weight decay 0.0001, cosine scheduling and validation-loss checkpoint selection. One seed limits uncertainty estimates. The shared release guard uses sustained closed commands, horizontal transport, descent from the observed peak and proximity to the predicted waypoint. It latches the gripper open after release. Its thresholds were chosen during validation diagnostics.

## Evaluation

Stable success requires a bowl within 0.06 m horizontally of the plate, height difference from −0.01 to 0.10 m and an open command for ten consecutive checks. Each rollout is limited to 180 steps. Pair success requires both target assignments to succeed. Comparisons resample matched scene pairs 2,000 times within each task and context family using seed 7. These intervals describe scene sampling under one trained checkpoint per arm.

Swapped contexts test sensitivity to relevant evidence. An irrelevant audit marker tests nuisance sensitivity. The last-layer and no-guard ablations test components of the implementation. An evaluator-only lift proxy requires a rise of at least 0.04 m, a closed command and end-effector proximity for three checks. It is a proxy for a lift and does not measure contact. For early rollouts without this instrumentation, a repeat is used only after checking the original outcome, step count and first action.

Live timing starts with an in-memory observation and resident models. It includes actual model generation and tool dispatch, plus replay or subgoal generation when required. Camera acquisition, reset and model loading are excluded. The [reproduction guide](REPRODUCTION.md) lists the environments, pinned assets and commands.

## Source snapshot provenance

The server's simulator adapter had one additional trailing newline compared with the earlier public source. The file was synchronized to preserve the exact recorded source hash. The executable code was unchanged. This public commit was created after the relevant runs. It does not change their timestamps or original reports.
