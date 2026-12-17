# ACAA-Residual — Public handoff

Stage 2 was formally accepted on 2026-12-18. The frozen baseline is [v0.8.2-ablation](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.8.2-ablation). This handoff describes reusable evidence and interfaces for the separate research branch. The private inventory contains actual installation paths, individual artifact hashes, environment details, per-run scene lists and resource snapshots.

## Evidence and artifacts

- [Stage 2 report](REPORT.zh-CN.md), [English technical report](../../paper/Agent-Conditioned-Action-Adapter_stage2.pdf), [acceptance](ACCEPTANCE.md), [reproduction guide](REPRODUCTION.md) and [research decisions](RESEARCH_DECISIONS.md).
- [Policy artifact guide](POLICY_ARTIFACTS.md) links the project-trained checkpoints. The [Stage 2 manifest](runs/stage2_policy_exports_001.json) and [replicated baseline manifest](runs/stage2_baseline_exports_001.json) contain individual hashes.
- ACAA-stage2-policies.zip SHA-256 is 59251ad6e8077a579a5ef35ee2cef927bae9cb1289c74264cc22e035e10a2ee6.
- ACAA-stage2-baselines.zip SHA-256 is 45bbfcd876d71e4328bf87f04f454f740828ac0a47759cf010d65eced2132cd1.
- The original Stage 1 sidecars and hashes are documented in the [Stage 1 artifact guide](../POLICY_ARTIFACTS.md). Exported inference sidecars can differ from training checkpoints.
- [Complete statistics](runs/stage2_closed_loop_summary_001.json), [run index](runs/stage2_closed_loop_index_001.json), [export audit](runs/stage2_closed_loop_audit_001.json) and [negative results](NEGATIVE_RESULTS.md) preserve the evaluation record. Reused scores and duplicate sources do not add independent rollouts.
- The frozen Fast-RUA backbone, simulator assets and raw demonstrations are acquired separately under their respective terms. The [model lock](../../requirements/agent-py310-linux-cu126.lock) and [simulator lock](../../requirements/simulator-py310-linux.lock) describe the recorded environments. No project-wide license has been selected.

## Interfaces

The [capture script](../../scripts/capture_context.py) executes a controlled tool, appends its real return and replays the conversation with hidden states enabled and caching disabled. Layers 8, 16, 24 and 32 are stored with token positions and IDs. The selected tensor has shape [layers, selected tokens, 2560]. The recorded span uses a half-open interval. [Tool-span pooling](../../scripts/stage2_anchored.py) averages positions within the first task-tool return. The final-token alternative pools up to 12 positions after the return. [Context batching](../../scripts/policy_runtime.py) uses right padding with True for ignored positions. The boundary is known from provenance.

Policy RGB is the rotated agent-view image resized to 64 by 64. Raw proprioception contains end-effector position, quaternion and two gripper joint positions. Previous gripper sign and normalized command age extend the state from 9 to 11 values. [Grounded policy code](../../scripts/stage2_grounded.py) predicts bowl and plate keypoints, uses fixed camera geometry and a near/far readout to select a target, and predicts a normalized goal and gripper logit from state and target/plate positions. Visual training uses privileged geometry. Inference uses predicted keypoints, calibrated plane reconstruction and a fixed relative-distance rule.

[Waypoint and guard code](../../scripts/waypoint_runtime.py) recovers expert goals from unsaturated actions, scales goal displacement by 0.05 m and clips it to [-1,1]. Rotation commands are zero for this controller. Release Guard can override the gripper after sustained closure, horizontal transport and descent. The no-guard comparison uses the learned command. The Stage 1 waypoint policy predicts a sequence and executes its first action at each step.

## Scene use

Task 0 used IDs 0–23 for training, 24–29 for validation and 30–49 for diagnostic testing. Task 1 used IDs 0–23 for diagnostics, with 20 complete context pairs per family. Tasks 2 and 8 requested IDs 0–49. Task 2 retained 47 pairs after excluding 10, 34 and 42. Task 8 retained 44 after excluding 16, 19, 25, 28, 29 and 41. See the [holdout audit](runs/stage2_holdout_audit_001.json) for the exact criteria.

All these tasks have been examined. New work needs fresh scene and task holdouts, with paired assignments and variants kept together. Fit preprocessing on training data only. Check image and layout overlap and keep new tests separate from model selection. The additional Stage 1 seeds were registered after holdout exposure.

## Reuse and limits

[Projection](../../scripts/stage2_spatial.py), [context pooling](../../scripts/stage2_anchored.py), [relative controller](../../scripts/stage2_relative_control.py), [evaluation](../../scripts/stage2_evaluate.py), [probes](../../scripts/stage2_probes.py) and [causal tests](../../scripts/stage2_causal.py) provide reusable components. [Spatial diagnostics](SPATIAL_GROUNDING.md) and [oracle results](ORACLE_EXPERIMENTS.md) explain the known execution and grounding limitations.

The tool response explicitly contains the descriptor. Simple controls matched the tool-span readout under tested perturbations. The learned chain failed to transfer reliably across layouts. The relative-coordinate controller did not resolve this failure. Real-robot performance and free-form reasoning transfer remain untested. This handoff does not authorize new training, a Goal 03 launch, submission or a license change.
