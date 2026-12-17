# Method candidates

Candidate approaches include paired consistency with relevant-context supervision, visual grounding queries, selective layer conditioning and cached handoff. Select a method after diagnosing the observed failure. Check collapse and excessive invariance with relevant changes and matched controls.
# Method candidates

The first candidate combines a compact descriptor readout, visual keypoints and a shared goal-conditioned controller. The readout is trained with clean examples and paired nuisance consistency. A clean-only readout is the matched ablation. The detector predicts two bowl centers and the plate center, then calibrated geometry binds the relative descriptor to an object.

The candidate adds privileged keypoint and position supervision. Its controller and known camera plane are shared across comparisons. This is a diagnostic candidate whose novelty and usefulness remain unestablished. Reject it if the simpler correct-descriptor condition explains the outcome or if grounding fails on new layouts.

Other candidates include token selection and cached handoff. They remain deferred until the spatial and nuisance experiments clarify the bottleneck.


## 2026-12-17 · First grounded candidate

The candidate was trained with seeds 7, 19 and 31 on Task 0 scenes 0–23. Scenes 24–29 selected visual and controller checkpoints. It predicts the two bowl centers and plate from RGB, reconstructs world positions on calibrated planes, and uses a linear readout of pooled Agent states to choose near or far. A learned goal-conditioned controller executes the action. The clean and paired-consistency readouts share each seed's visual model and controller.

The visual model and controller receive privileged training keypoints and positions. The geometric selection rule is explicit. The robust readout was trained on clean, metadata and format examples with a consistency penalty. It was less stable than the clean readout under the held-out position perturbation. The archived object note disrupted both. The candidate remains unproven and may be rejected after closed-loop and independent-layout tests. Training histories and checkpoint hashes are in `runs/stage2_train_grounded_001.json`.


## 2026-12-17 · Pre-registered tool-return readout

The observed position and object-note perturbations motivate a minimal alternative to pooling the final twelve tokens. Select the recorded first task-tool response span by tool identity and order, before any archive response. The selector does not inspect the target descriptor at inference. Average its hidden states, then train the same linear readout with the same clean, metadata and formatting training examples and consistency loss as the original candidate. This requires reliable tool-span provenance and may not generalize to agents with multiple relevant responses.

Compare four fixed variants, with seeds 7, 19 and 31 and the unchanged grounded vision/controller for each seed. The primary variant uses all four layers and paired consistency. Ablations use clean-only training, the last layer of the tool span, and the last layer of the final-token span. Train only on Task 0 scenes 0–23. Evaluate all variants on diagnostic Tasks 0 and 1 and the preregistered Tasks 2 and 8 without selecting among them on holdout results. Report relevant-context sensitivity alongside nuisance invariance. No claim of novelty or success is made before testing.



## 2026-12-17 · Diagnostic tool-span readout result

On Task 0 test scenes, all three seeds decoded 80/80 descriptor records from the tool span for every tested variant. The original final-token readout decoded 66/80, 65/80 and 65/80 under the position perturbation and 60/80 for each seed with the archived object note. The last-layer tool-span variant and clean-only tool-span variant also reached 80/80. The result is consistent with the explicit descriptor appearing in the selected tool response. It does not establish an advantage from multiple layers or consistency training.

Task 1 descriptor decoding was 88/88 for each tool-span variant and seed. This measures the descriptor, not visual grounding or successful execution. The selected span is the first task-tool response, so multi-call settings with ambiguous relevance remain outside this test. The closed-loop comparison and independent-task results are pending. Full per-family counts and source hashes are in `runs/stage2_anchored_probe_001.json`.


## 2026-12-17 · Relative execution control candidate

The guarded position oracle failed on Task 1 despite true initial target and plate positions, while the scripted waypoint oracle succeeded. Register a minimal execution comparison before testing independent tasks. Train a controller that omits absolute world XY, takes target and plate offsets from the end effector and predicts the next displacement. Keep end-effector height, orientation, gripper state and history. This design is invariant to a common horizontal translation of its inputs, a property checked in a unit test. Physical robot dynamics may still depend on world position.

Use the same demonstrations, recovered goals, training and validation scenes, optimizer, loss weights, 100 epochs and seeds 7, 19 and 31 as the original grounded controller. Freeze the corresponding visual detector and tool-span readout. First evaluate true-position and anchored-context conditions on Tasks 0 and 1. Compare with the original controller under the same conditions. Only after recording the diagnostic result, run the fixed controller on Tasks 2 and 8. Report negative findings and any missing comparisons. No holdout result selects the method.

## 2026-12-17 · Relative execution diagnostic

The relative-coordinate controller removes absolute horizontal world coordinates and predicts displacement using target and plate offsets from the end effector. Its input representation is invariant to a common horizontal translation. Robot dynamics and reachability can still vary with position.

With the tool-span readout, Task 0 paired success was 7/20, 8/20 and 7/20 for seeds 7, 19 and 31. The original controller achieved 16/20, 20/20 and 18/20. The mean paired difference was -53.3 percentage points, with a crossed 95% bootstrap interval of -71.7 to -33.3 points. The position-oracle comparison was 8/20, 9/20 and 8/20 against 15/20, 20/20 and 17/20. Both controllers had 0/20 on Task 1 for every seed.

The candidate's translation-invariant input did not improve the diagnostic tasks. Keep the preregistered comparison on Tasks 2 and 8 without tuning or selecting a method from those results. The task is a controlled near/far assignment and the controller has privileged position supervision. [Raw records](runs/stage2_relative_diag_records_001.jsonl) and [paired statistics](runs/stage2_relative_diag_summary_001.json) identify all conditions.

## 2026-12-17 · Fixed holdout evaluation

The relative controller was evaluated on Tasks 2 and 8 after recording its diagnostic failure. The original tool-span candidate achieved 0/47 and 0/44 pairs per seed. The relative candidate achieved 0/47 on Task 2 and 1/44, 0/44 and 3/44 on Task 8. Its Task 8 mean difference was +3.0 percentage points, with a crossed bootstrap interval of 0.0 to 9.1 points. Its Task 0 performance fell substantially.

These results do not establish a general improvement. The relative parameterization is retained as a tested candidate. No model or checkpoint was selected using the holdout outcomes. The candidate remains dependent on privileged geometric supervision and the release guard.

## Final candidate assessment

The tool-span readout matched clean-only, last-layer and pretrained-text controls on the measured perturbations. The relative controller degraded Task 0 and achieved 1/44, 0/44 and 3/44 pairs on Task 8. These results support a focused diagnostic finding and leave broadly transferable method improvement unproven. The [final report](REPORT.zh-CN.md) includes the replicated baseline comparison.
