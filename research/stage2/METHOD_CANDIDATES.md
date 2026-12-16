# Method candidates

Candidate approaches include paired consistency with relevant-context supervision, visual grounding queries, selective layer conditioning and cached handoff. Select a method after diagnosing the observed failure. Check collapse and excessive invariance with relevant changes and matched controls.
# Method candidates

The first candidate combines a compact descriptor readout, visual keypoints and a shared goal-conditioned controller. The readout is trained with clean examples and paired nuisance consistency. A clean-only readout is the matched ablation. The detector predicts two bowl centers and the plate center, then calibrated geometry binds the relative descriptor to an object.

The candidate adds privileged keypoint and position supervision. Its controller and known camera plane are shared across comparisons. This is a diagnostic candidate whose novelty and usefulness remain unestablished. Reject it if the simpler correct-descriptor condition explains the outcome or if grounding fails on new layouts.

Other candidates include token selection and cached handoff. They remain deferred until the spatial and nuisance experiments clarify the bottleneck.
