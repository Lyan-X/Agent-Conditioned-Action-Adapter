# Research decisions

## 2026-12-16 · D1 · Scope of the contribution

ActMem already uses history-derived latent memory to condition continuous actions. Unified-RUA integrates tools and continuous trajectories. The proposed contribution is a controlled study of a separate policy interface after executed tool returns.

## 2026-12-16 · D2 · Backbone selection

Use the pinned Fast-RUA-4B-SFT checkpoint with its native tool schema and sandbox. A custom read-only dispatcher connects the compatibility gate to LIBERO state. The model and harness remain separately identifiable.

## 2026-12-16 · D3 · Provenance of context

A tool call becomes evidence only after the registered function executes and its result is included in the model forward. Record token spans, layers, checkpoint revision and run identifiers.

## 2026-12-16 · D4 · Matched interfaces

Compare current-only, structured, complete text, generated subgoal and post-return latent routes using the same underlying evidence. Report differences in parameters, tokens and end-to-end cost.

## 2026-12-16 · D5 · Licensing and public artifacts

Publish cleared project documentation and original code. Select a project-wide license only after authority to grant it is confirmed. Exclude third-party weights, datasets and source copies.

## 2026-12-16 · D6 · Compatibility evidence

The prompted read-only state query and subsequent hidden-state capture passed in G1_20261216_008. The gate establishes runtime compatibility. A counterfactual task and a trained policy remain necessary to test the research hypothesis.

## 2026-12-16 · D7 · Initial benchmark scope

Use fixed initial-state splits for the first two controlled context families. Report that the underlying task family is shared across splits. The first pilot found no successful closed-loop episodes under eight-action replanning, so inspect control errors before interpreting interface differences.

## 2026-12-16 · D8 · Shared waypoint control

Direct action-chunk rollouts failed in G6. G7 predicts waypoints and a gripper logit. The shared release guard addresses a validation failure in which the latent policy held the gripper closed. It uses end-effector motion and predicted goals. Its task-specific assumptions and a no-guard ablation must be reported.

## 2026-12-16 · D9 · Holdout and comparison

Use task 1 only for evaluation. Preserve failed expert attempts and evaluate complete pairs. The task shares object categories with task 0. Compare five interfaces with the same data and training budget. The text baseline learns its encoder from scratch and the subgoal is a deterministic rendering. The latent model receives pretrained features.

## 2026-12-16 · D10 · Narrow the contribution

The [planner-to-VLA study](https://arxiv.org/abs/2612.23105) already tests text content, format, planner outputs and context interventions across multiple VLA families. ActMem also compares latent and text conditions. The claim is limited to this implementation, controlled tool-return provenance and measured tradeoffs. See the [method review](closest_work_analysis/README.md).

## 2026-12-17 · D11 · Interpret the transfer failure

The fixed task-1 evaluation has no successful primary scene pairs. The normal latent policy's first actions and lift proxies show substantial failure on this scene task. Context swapping improves episode counts without producing a successful pair. Keep the fixed results and avoid tuning against this test set. A future study should register new scene tasks and inspect the source of the transfer gap.

## 2026-12-17 · D12 · Interpret latency by comparator

G22 shows a lower median for latent than for a second generated subgoal in this implementation. Full text was faster than latent. Report both comparisons with the full replay cost and the restricted timing boundary. A cached implementation remains a separate untested route.

## 2026-12-17 · D13 · Preserve the fixed evaluation

Keep the task-1 failures and single-seed comparisons as reported. The post hoc first-action and lift analysis identifies a transfer gap without isolating its cause. Future work should preregister new scene tasks and multiple seeds, with a stronger text baseline and a separate cached handoff measurement. See [the next research decision](../NEXT_RESEARCH_DECISION.md).
