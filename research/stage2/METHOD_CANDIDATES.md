# Method candidates

Candidate approaches include paired consistency with relevant-context supervision, visual grounding queries, selective layer conditioning and cached handoff. Select a method after diagnosing the observed failure. Check collapse and excessive invariance with relevant changes and matched controls.
# Method candidates

The first candidate combines a compact descriptor readout, visual keypoints and a shared goal-conditioned controller. The readout is trained with clean examples and paired nuisance consistency. A clean-only readout is the matched ablation. The detector predicts two bowl centers and the plate center, then calibrated geometry binds the relative descriptor to an object.

The candidate adds privileged keypoint and position supervision. Its controller and known camera plane are shared across comparisons. This is a diagnostic candidate whose novelty and usefulness remain unestablished. Reject it if the simpler correct-descriptor condition explains the outcome or if grounding fails on new layouts.

Other candidates include token selection and cached handoff. They remain deferred until the spatial and nuisance experiments clarify the bottleneck.


## 2026-12-17 · First grounded candidate

The candidate was trained with seeds 7, 19 and 31 on Task 0 scenes 0–23. Scenes 24–29 selected visual and controller checkpoints. It predicts the two bowl centers and plate from RGB, reconstructs world positions on calibrated planes, and uses a linear readout of pooled Agent states to choose near or far. A learned goal-conditioned controller executes the action. The clean and paired-consistency readouts share each seed's visual model and controller.

The visual model and controller receive privileged training keypoints and positions. The geometric selection rule is explicit. The robust readout was trained on clean, metadata and format examples with a consistency penalty. It was less stable than the clean readout under the held-out position perturbation. The archived object note disrupted both. The candidate remains unproven and may be rejected after closed-loop and independent-layout tests. Training histories and checkpoint hashes are in `runs/stage2_train_grounded_001.json`.
