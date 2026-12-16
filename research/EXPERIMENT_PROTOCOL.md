# Paired manipulation protocol · v0.1

[Concept](CONCEPT_V0.1.md) · [Overview](../README.md)

## Design

Plan at least 20 held-out pairs per task family and interface. Register the scene IDs, initial states, seeds, instructions and valid targets before evaluation. Keep both members of each pair in the same split. Separate demonstration and evaluation scenes and vary language templates.

| Family | Intervention | Expected behavior |
| --- | --- | --- |
| Tool result | A real call to a controlled lookup returns a different owner-to-object mapping | Move the corresponding object |
| Interaction history | An earlier instruction assigns a different object to the same user | Follow the earlier assignment |
| Negative control | Change an irrelevant record while holding the assignment fixed | Preserve the target |

For each pair, compare the initial image hashes, robot state and current instruction. Counterbalance positions and object identities. Keep success labels, simulator metadata and expert actions out of the policy inputs.

## Interfaces

Compare no agent context, an agent-generated subgoal, full available text, structured fields and post-return hidden states. Give the four informed methods access to the same source evidence. Derive structured fields without privileged labels. Report both the agent’s decision accuracy and policy performance. Keep controller, demonstrations and training budget matched and disclose differences.

## Analysis

- Count a pair as successful only when both episodes satisfy their respective task predicates. Report numerator, denominator, per-episode success and wrong-target selections separately.
- Use the same held-out pairs to compare interfaces. Resample pairs together within task family for uncertainty estimates.
- Time the handoff from availability of common evidence to the first executable command. Also measure end-to-end latency from observation, including agent inference and tool time. Report sample counts, median, p95 and hardware. Charge any extra forward pass to the method that needs it.
- Retain policy failures. Record infrastructure errors and retries separately. Publish exclusions, negative results and protocol changes with their reasons.

## First implementation check

Trace one actual tool request and response through the model input. Verify the hidden states were captured after the return. Swap the return while fixing the scene and check that the conditioned action path receives the updated representation. Only closed-loop trials can establish task success.

**Status** — The compatibility gate, paired data collection, five interface training runs and validation comparison are complete. A second task supplies an evaluation holdout. The fixed test matrix and ablations are tracked in the [research log](RESEARCH_LOG.md). The textual subgoal is a deterministic rendering of the actual returned descriptor. The guard and its limits are described in [the controller note](WAYPOINT_CONTROLLER.md).

## Stage gates

1. Pin the model and processor, execute a real tool, replay the result and record exact token and layer spans.
2. Audit action units, gripper semantics, camera frames, controller frequency and success predicates.
3. Collect successful demonstrations with provenance and split paired scenes before feature extraction. Label any privileged-state expert explicitly.
4. Train and reload each interface under matched evidence, labels and budgets.
5. Evaluate held-out pairs in closed loop and report controls, uncertainty, failures and end-to-end costs.

The planned native trajectory comparison depends on a compatible evaluator. Changes to this protocol should be dated and explained.

## Actual first benchmark

See [the benchmark specification](BENCHMARK.md) for the scene-level split, controlled tool and history families, action contract and limits. The underlying task family is shared across splits.

## Stage 1 completion

The primary matrix, generated-subgoal comparison, live timing, context swaps and selected ablations are complete. [Results](STAGE1_RESULTS.md) and the [technical report](../FINAL_REPORT.md) document the fixed evaluation and subsequent diagnostic analysis. The first task is exploratory because a pilot informed controller selection. The second task was held out from training, with two scenes inspected for expert feasibility. The paired bootstrap intervals describe scene variation conditional on a single trained checkpoint per arm.
