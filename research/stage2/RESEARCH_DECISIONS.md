# Stage 2 research decisions

## 2026-12-17

The user accepted v0.6.1 as Stage 1 PASS. Freeze its release and retain the original results. Both observed tasks are diagnostic data for Stage 2.

Live mapping checks found no discrepancies in 74 resets. Relative descriptors remain decodable on Task 1, while the frozen policy predicts first waypoints far from many intended targets. Text and structured policies show a similar first-waypoint failure. Prioritize the spatial binding and execution checks. The evidence supports a shortcut hypothesis and does not isolate a sole cause.

The Task 0 audit-marker decline motivates a controlled nuisance benchmark. Train any new method on training scenes only. Evaluate held-out scenes and report relevant changes alongside nuisance invariance. Preserve the shared-controller dependency in all success claims.

Use explicit visual grounding and a compact context readout as candidates. Compare them with simple structured and text interfaces under matched execution. The literature already contains latent conditioning, spatial steering, probing and counterfactual guidance. Any novelty claim must identify a narrower demonstrated contribution.


## 2026-12-17 · Decision after causal and robustness diagnostics

Continue with a minimal visual grounding candidate and matched clean readout. The frozen policy's last selected layer carries information that affects target choice on Task 0. Task 1 remains poorly grounded in first-waypoint prediction. The initial consistency objective is insufficient for context-position and object-note shifts. Keep all variants and avoid a broad robustness claim.

The planned independent tasks remain fixed at IDs 2 and 8, with initial states 0–49. Their original language goals are outside this controlled near/far experiment. Compare the candidate against the clean readout, frozen Stage 1 policies, structured and pretrained text interfaces and layered oracles. Record controller dependence and use matched scene/seed uncertainty.


## 2026-12-17 · Freeze the evaluation plan

All seven Stage 1 exported policies match their published byte counts and SHA-256 values. The full revised translation passed expert feasibility in 20/20 scene pairs. Freeze candidate seeds and the independent task IDs before inspecting policy results. Use image hashes to exclude exact diagnostic overlaps and report any overlap between holdout tasks.

The grounded candidate has a binary context interface, so the same physical rollout can be scored for both intended targets when the action inputs coincide. We will check this reuse against a direct closed-loop pilot. The candidate and text-only baseline share the same privileged visual and controller supervision. We will report these limits in any method claim.


## 2026-12-17 · Decision after the guarded oracle ladder

Task 1 failed in paired success even with true positions, while the scripted waypoint schedule succeeded on all 40 episodes. Prioritize separating learned execution failures from context selection. Retain the shared-controller and no-guard tests. A change in phase scheduling accompanies the waypoint oracle, so avoid assigning the entire gap to one learned component.

Register the tool-return-span readout as an exploratory candidate. Diagnostic decoding is stable across the tested nuisance variants, and clean-only and last-layer tool readouts perform equally well. The explicit descriptor in the tool response makes a structured interface an essential control. The independent-task results remain reserved for the fixed evaluation.


## 2026-12-17 · Guarded context results

The clean and paired readouts reached the same 90% Task 0 tool paired success in clean context. Under the position perturbation the paired readout reached 26.7% and the clean readout 90%. Both failed the object-note condition. The paired loss did not generalize to the tested nuisance shifts. The tool-span alternative is a focused control, with an explicit descriptor and a known response boundary. The relative controller remains fixed for its diagnostic comparison.

## 2026-12-17 · Relative-coordinate diagnostic decision

The fixed relative controller reduced Task 0 tool paired success from 54/60 seed-scene outcomes to 22/60. The position oracle likewise declined from 52/60 to 25/60. The 20 scenes are shared across three seeds. Task 1 paired success remained zero for both controllers. The results do not support this change as a remedy. Preserve the trained checkpoints and evaluate the fixed candidate on the preregistered independent tasks without adjustment.

## 2026-12-17 · Independent evaluation decision

The frozen candidates did not establish transferable paired manipulation. Retain the tool-span result as evidence of stability under specific diagnostic text perturbations. Its explicit descriptor and shared privileged geometry limit the claim. The relative controller's small Task 8 gain does not support a general improvement and it degraded Task 0. No holdout-based tuning or method selection followed. Continue the fixed baseline, spatial and release controls before choosing the next research direction.

## 2026-12-17 · Additional baseline seed replication

The frozen Stage 1 latent, full-text and structured policies have only one training seed. Replicate these three architectures with seeds 19 and 31 using the original Task 0 demonstrations, splits, 60 epochs, batch size 64, stride 4, learning rate 0.0003 and validation-loss checkpoint selection. Retain the original seed 7 and its existing measured runs.

This replication was decided after observing the Stage 2 holdout results. The additional baselines are therefore a post hoc fairness check. No training, checkpoint choice, scene selection or method tuning may use the holdout outcomes. Evaluate the fixed recipes on Tasks 0, 1, 2 and 8 with the existing exclusion lists and report all seeds.

## 2026-12-17 · Frozen baseline matrix completed

All seven frozen Stage 1 interfaces were evaluated on Tasks 0, 1, 2 and 8 with the shared guard. Each had zero paired successes on Tasks 1, 2 and 8 at seed 7. Task 0 full text achieved 19/20 tool and 20/20 history pairs, while latent achieved 18/20 in each. This reproduces the controlled Stage 1 comparison under the Stage 2 stable-placement evaluator.

The [matrix index](runs/stage2_frozen_baseline_index_001.json), [records](runs/stage2_frozen_baseline_records_001.jsonl), [compressed traces](runs/stage2_frozen_baseline_traces_001.jsonl.gz) and [paired summary](runs/stage2_frozen_baseline_summary_001.json) preserve all 28 runs. Replication of the key latent, text and structured policies at seeds 19 and 31 is underway. These extra seeds were registered after holdout exposure and use the original training recipe.

## 2026-12-18 · Stage 2 evidence review

The additional six Stage 1 baseline policies completed the fixed comparison. This replication was registered after holdout exposure and used the original training and validation splits. The tool-span method matched the pretrained-text readout and did not outperform structured context. The relative controller did not repair transfer. The final audit verifies 540 run entries and separates direct, reused and duplicate records.

Submit the controlled mechanism findings and negative transfer results for review. Retain the candidate as a diagnostic baseline. Future method development should use new tasks and explicit execution controls. The current evidence does not establish broad novelty, autonomous reasoning transfer or real-robot performance. No formal submission or project-wide license is authorized by this decision.

## 2026-12-18 · Owner acceptance and freeze

The project owner accepted Goal 02 as PASS. Preserve the [frozen evidence](ACCEPTANCE.md), including negative results and the post hoc status of supplemental seeds. The independent ACAA-Residual branch receives the [sanitized handoff](RESIDUAL_HANDOFF_PUBLIC.md). No new large-scale experiment, controller tuning, Goal 03, submission or project-wide license is authorized.
