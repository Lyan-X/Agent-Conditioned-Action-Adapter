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

## 2026-12-16 · Paired demonstrations and context capture

- Question — Does the task require a controlled context change when current observations are fixed?
- Method — G3_20261216_002 uses a privileged-pose Cartesian expert on two bowl assignments per LIBERO-Spatial scene. G4_20261216_002 executes the order lookup or the earlier inspection call and captures Fast-RUA states after the actual return.
- Conditions — 50 initial states, split 24 training, six validation and 20 test scenes. Both assignments remain in the same split. Tool and history formulations reuse the same demonstrations.
- Results — 100 of 100 expert trajectories met the placement predicate. All 200 controlled tool calls and replays passed. Every paired initial RGB image and proprioceptive vector matched. The median expert placement error was 0.0057 m.
- Limitations — One underlying LIBERO task and scene family. The controlled registry and inspection catalog use simulator information. Policy inputs exclude privileged object poses.
- Next — Train and compare matched interfaces on the held-out scenes.
- Evidence — [Public aggregate and pair audits](runs/G3_G4_20261216_summary.json). The commit introducing this entry contains the generator and audit code.

## 2026-12-16 · Trained action interfaces

- Question — Can the learned adapter use the captured context for continuous control?
- Method — G5_20261216_002 trains current-only, full text, structured and latent policies with the same expert trajectories, splits and 60 epochs. Each predicts eight normalized actions.
- Conditions — Seed 7, stride four, batch size 64, AdamW and cosine scheduling. Checkpoints are selected by validation weighted MSE.
- Results — Best validation loss was 0.00919 current-only, 0.00877 text, 0.00726 structured and 0.00895 latent. These offline losses do not establish closed-loop success.
- Failure — In G6pilot_20261216, all four interfaces failed the first held-out scene across both targets and both context families. The eight-action receding horizon needs diagnosis.
- Next — Inspect real rollout traces and compare shorter replanning. Evaluate the full held-out set after fixing the control protocol.
- Evidence — [Training report](runs/G5_20261216_002_training.json) and [pilot reports](runs/). Checkpoints are identified by SHA-256 and remain outside Git.

## 2026-12-16 · Waypoint control and independent task

- Question — Can a learned waypoint policy use the context in stable closed loop?
- G7 trained four waypoint interfaces, and G7sub trained the textual subgoal baseline. Seed 7, 60 epochs, batch 64 and stride four. Best validation losses were 0.00998 current, 0.00755 subgoal, 0.00801 text, 0.00857 structured and 0.00790 latent. [Training](runs/G7_20261216_001_training.json) · [Subgoal](runs/G7sub_20261216_001_training.json).
- The first unguarded latent validation pilot succeeded in 0 of 4 episodes. Trace inspection showed a closed gripper after transport. A shared release guard uses only proprioception and predicted waypoints. The guarded pilot succeeded in 4 of 4 episodes under ten consecutive placement checks. [Pilot evidence](runs/G7_20261216_pilots.json).
- G8 collected 48 expert trajectories across 24 prespecified task-1 scenes. Forty-four succeeded. Four failed during transfer. G9 executed 88 calls for successful demonstrations and yielded 20 complete pairs per family. [Audit](runs/G8_G9_20261216_summary.json).
- G10 re-executed 80 recorded calls with irrelevant audit metadata. All 80 original token hashes matched before replay, and all changed inputs retained the target and original tool result. [Audit](runs/G10_20261216_001_summary.json).
- G11_001 completed live calls but failed while assembling the regression report. G11_002 repeated the measurement successfully. The complete parameter hash, fixed logits and tool generation remained unchanged after a sidecar optimizer step. [Live measurements and regression](runs/G11_20261216_002_interfaces.json).
- In G11_002, median observation-to-action time was 1.281 s for full text and 1.567 s for latent context. Ten trials per interface used resident models. Camera acquisition and reset were excluded. Text subgoals were rendered deterministically.
- G12 evaluated the fixed guard on six validation scenes. Latent succeeded in 23 of 24 episodes. Full text and subgoal each succeeded in 22 of 24. Structured succeeded in 20 of 24 and current-only in 12 of 24. [Validation pairs](runs/G12_20261216_validation_summary.json).
- G13 trained a last-layer ablation with the same budget. Its best validation loss was 0.00840. The guarded validation rollout succeeded in 20 of 24 episodes. [Training](runs/G13_20261216_001_training.json).
- Decision — Freeze the controller and evaluate all five interfaces, swaps, nuisance replay and the last-layer and no-guard ablations. Task-0 test results remain exploratory because its first scene informed the direct-action diagnosis.

## 2026-12-16 · Additional comparison and diagnostics

The preregistered matrix retains the deterministic descriptor-to-subgoal baseline. A separately tracked comparison generates a new textual subgoal with the frozen agent after the same executed tool turn. Generation failures and malformed text remain part of this comparison. Its training and test reports will be identified separately.

An evaluator-only lift proxy records sustained object rise, gripper closure and end-effector proximity. Object poses are never given to the policy. The proxy is not a contact measurement. Early matrix jobs that lack this instrumentation will be repeated under new run identifiers and checked against the original outcomes.

## 2026-12-16 · Additional literature review

The method-level review identified a close planner-to-VLA context study. It includes context replacements, feature probes and planner-output experiments. The [review](closest_work_analysis/README.md) records overlap with ACAA and the limits of our comparison. The fixed experiments continue without changing the benchmark.

## 2026-12-17 · Fixed primary matrix

The 18 fixed jobs completed with 80 episodes per job. Each task and context family contains 20 matched scene pairs. [Task 0](runs/PRIMARY_task0.json) and [task 1](runs/PRIMARY_task1.json) contain the aggregate outcomes and paired bootstrap differences. The generated-subgoal comparison is still running.

On task 0, the four-layer latent policy succeeded on both assignments in 18 of 20 tool pairs and 18 of 20 history pairs. Full text achieved 19 of 20 and 20 of 20 respectively. The latent-minus-text differences were −5 percentage points for tools and −10 for history, with paired 95% bootstrap intervals of −20 to +10 and −25 to 0. Swapped latent contexts produced no successful pairs. The irrelevant audit marker reduced tool pair success from 18 of 20 to 10 of 20.

On task 1, every primary arm had zero successful pairs in each family. The latent policy succeeded in 5 of 40 episodes per family, while its swapped control succeeded in 15 of 40. Lift diagnostics across both families recorded 10 correct first lifts, 30 wrong first lifts and 40 episodes without a detected lift for the normal latent policy. The proxy uses object rise, gripper command and end-effector proximity. It does not establish contact.

The test does not support reliable transfer to task 1. The task-0 result is exploratory because a pilot informed controller selection. After observing boundary estimates, the final report will add pointwise Wilson intervals for individual pair rates. Paired bootstrap differences remain the original analysis and can collapse at zero. No model, controller or task was changed in response to these outcomes.

## 2026-12-17 · Post hoc failure analysis

[The diagnostic summary](runs/STAGE1_failure_analysis_primary.json) compares each recorded first translation action with the intended and alternate scripted expert actions. It also reports the evaluator-only lift proxy. No training or controller changes were made.

On task 0, the latent policy's mean first-action translation MSE against the target was about 0.003 in both families. On task 1 it was 0.532 for tools and 0.515 for history. In each task-1 family, 20 of 40 first actions were closer to the intended expert action and 20 to the alternate. The metric uses normalized translation commands and can be insensitive to goals when actions saturate.

Task 1 produced 20 episodes per family without a detected lift, 15 with a wrong first lift and five with a correct first lift for the latent policy. Swapping contexts changed these counts to 20, five and 15. The same broad failure pattern occurs with text and structured inputs. These observations identify a transfer failure. They do not establish a single cause.

## 2026-12-17 · Generated subgoals and live timing

G19 and G20 generated textual subgoals after replaying verified actual tool returns. The frozen model used a second generation. All outputs were retained for training and evaluation. The [task-0](runs/G19_subgoal_summary.json) and [task-1](runs/G20_subgoal_summary.json) summaries measure literal descriptor matches. A missing literal phrase can be a valid paraphrase.

G21 trained the generated-subgoal policy under the same seed and budget. [Training](runs/G21_generated_training.json) selected a validation checkpoint with loss 0.007385. G23 closed-loop evaluation remains in progress.

G22 measured ten live trials per interface with resident models and actual tool dispatch. Median observation-to-action time was 1.2958 s for full text, 1.5765 s for latent and 1.9629 s for generated subgoal. The latent route replayed the full input. The timer excludes camera acquisition, reset and model loading. [Live records](runs/G22_live_interfaces.json) and the [mean stage breakdown](figures/latency_breakdown.svg) retain the measured components.

## 2026-12-17 · Stage 1 evidence and review

G23 completed both generated-subgoal evaluation jobs. The generated interface achieved 15/20 tool and 17/20 history pairs on task 0, with 0/20 in each task-1 family. [Task 0](runs/STAGE1_G23_t0_rollouts.json) and [task 1](runs/STAGE1_G23_t1_rollouts.json) retain episode outcomes.

G24 measured offline errors for the generated-subgoal policy on both tasks. [Task 0](runs/G24_t0_offline.json) and [task 1](runs/G24_t1_offline.json) accompany the other interface diagnostics. The completed [Stage 1 results](STAGE1_RESULTS.md) include paired intervals, timing and transfer failures. The generated-subgoal arm was added after the primary matrix.

The public [failure analysis](runs/STAGE1_failure_analysis.json) shows a strong task-1 mismatch between first actions and intended expert actions. The lift proxy and swapped controls suggest a transfer problem. Its cause remains unresolved. No further tuning used the test outcomes.

The [resource summary](runs/STAGE1_resources.json) covers 30 successful wrapped jobs, about 3.68 hours in total with a sampled peak of 11,091 MiB. Earlier collection and training are outside this subtotal. The [source map](runs/STAGE1_source_revisions.json) records exact matches where source hashes exist and marks missing early records. Seven exported policies passed strict loading and matching CPU probes. The [technical report](../FINAL_REPORT.md) is ready for user review.

## 2026-12-17 · Closed-loop release

[v0.5-closed-loop](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.5-closed-loop) was published at 2026-12-16 17:46:25 UTC, or 2026-12-17 01:46:25 in Shanghai. Its [tagged commit](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/commit/6903469103b7669126bd38b1c1a0705d08cd6711) preserves the primary episode records, control outcomes and actual simulator recordings. The original concept release remains unchanged.

## 2026-12-17 · Public comparison and clean-checkout verification

The [v0.6-comparison release](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.6-comparison) contains the technical report and seven policy sidecars. GitHub returned the same SHA-256 and byte size as the reviewed archive.

The first [public CI run](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/actions/runs/49864983237) failed one test because an ignored output directory was absent on a clean checkout. The checkpoint test and export test now use standard temporary directories. This engineering fix leaves the experimental evidence and release tag unchanged.

## 2026-12-17 · Clean-checkout verification

[v0.6.1](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.6.1) was published at 2026-12-16 18:00:46 UTC. It fixes temporary-directory assumptions in the checkpoint and export tests. The [public CI run](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/actions/runs/49865954795) passed the content scan, 78-file checksum verification and all 35 tests. The v0.6-comparison report and policy archive remain unchanged.

## 2026-12-17 · Stage 2 diagnostic audit

Stage 2 began from the accepted v0.6.1 baseline. Recorded and live scene checks found no target mapping discrepancies across 74 resets. [Frozen probes](stage2/REPRESENTATION_PROBES.md) decoded relative target descriptions on both tasks. [First-waypoint diagnostics](stage2/FAILURE_ATTRIBUTION.md) found large Task 1 spatial errors in latent, text and structured policies. The current evidence motivates spatial grounding and controller interventions. [Research decisions](stage2/RESEARCH_DECISIONS.md) record remaining uncertainties and the next experiments.

## 2026-12-17 · Stage 2 protocol and implementation

The [prospective protocol](stage2/EXPERIMENT_PROTOCOL.md) reserves new LIBERO-Spatial layouts before collecting their outcomes. The candidate uses a shared visual keypoint detector and learned controller with a clean or nuisance-trained context readout. The [oracle ladder](stage2/ORACLE_EXPERIMENTS.md) specifies which inputs are privileged. No candidate result is claimed yet.

Spatial pilots exposed collision and simulator-reset issues. The revised collector screens collisions, checks settled positions and validates the expert. [Spatial protocol](stage2/SPATIAL_GROUNDING.md) retains the changes and exclusions. The new projection and controller tests passed on CPU.


## 2026-12-17 · Stage 2 causal and robustness diagnostics

Paired frozen-policy interventions isolated a strong last-selected-layer effect on Task 0 target selection. Task 1 retained large waypoint errors. Controlled replay of seven context perturbations revealed that the first grounded readout fails under some unseen changes, including an unrelated object note. Training and pilot artifacts are recorded in `research/stage2/runs/`. The visual detector and controller use privileged supervision. Independent-layout and full closed-loop comparisons remain in progress.


## 2026-12-17 · Frozen artifacts and evaluation plan

All seven Stage 1 inference sidecars match the published hashes. The revised spatial translation has 20/20 complete expert pairs. The prospective closed-loop matrix now covers layered oracles, three grounded seeds, no-guard controls and frozen baselines. The independent task collection is underway. Physical binary-choice rollouts will be scored against both intended targets and checked against a direct run.

## 2026-12-17 · Stage 2 holdout audit and closed-loop launch

The two preregistered holdout tasks contained 47/50 and 44/50 complete expert pairs. The image audit found no exact overlap with diagnostic scenes or between holdouts. A direct four-episode run matched the counterfactual trajectory materialization. The formal oracle, three-seed grounded and no-guard matrices are running. Task 1 traces will retain predicted waypoints, executed actions and observed failure stages.


## 2026-12-17 · Guarded oracle ladder and tool-span readout

Completed eight guarded oracle runs. On Task 1, true positions gave 10/40 successful episodes and 0/20 successful pairs. Scripted waypoint execution gave 40/40 and 20/20. The difference motivates separate execution analysis. [Oracle records and statistics](stage2/ORACLE_EXPERIMENTS.md)

A tool-span readout decoded all 80 Task 0 and 88 Task 1 diagnostic records across the tested variants. Last-layer and clean-only tool-span controls matched it. The tool result explicitly contains the descriptor. Closed-loop comparisons remain underway. [Candidate design](stage2/METHOD_CANDIDATES.md)


## 2026-12-17 · Guarded context comparisons

Completed the three-seed grounded physical rollouts and materialized the preregistered contexts. On diagnostic Task 0, clean and paired readouts both reached 90% tool paired success. The position shift reduced the paired readout to 26.7%, and the archived object note reduced both to zero. Task 1 paired success was zero throughout. [Records](stage2/runs/stage2_diagnostic_guard_records_001.jsonl) and [statistics](stage2/runs/stage2_diagnostic_guard_summary_001.json) include the matched results.


## 2026-12-17 · Execution and trace diagnostics

For the grounded Task 0 tool condition at seed 7, removing the guard reduced paired success from 16/20 to 9/20 while correct first lifts remained 39/40. Task 1 remained at 0/20 pairs. Frozen Stage 1 Task 1 traces show 20/40 without target approach and 15/40 wrong first lifts in each family. These are observed stages. The relative controller and additional no-guard seeds remain under evaluation. [Ablation](stage2/ABLATION_STUDIES.md) · [Trace analysis](stage2/FAILURE_ATTRIBUTION.md)

## 2026-12-17 · Relative execution diagnostic

The fixed relative-coordinate controller completed three-seed diagnostic evaluation. Task 0 tool paired success fell from 54/60 to 22/60 seed-scene outcomes. With true positions, it fell from 52/60 to 25/60. Both controllers had zero paired successes on Task 1. These outcomes share 20 scenes across seeds. The input invariance property alone did not improve execution. The independent-task evaluation will retain the registered controller unchanged. [Diagnostic record](stage2/runs/stage2_relative_diag_summary_001.json).

## 2026-12-17 · Action consistency analysis

We measured first-command and waypoint changes on fixed initial observations across the recorded context variants. The tool-span readout preserved target response under the archived object note in the diagnostic tasks. Clean-only and last-layer tool-span controls matched it. The offline actions matched 23,040 materialized closed-loop actions within 1e-5. [Summary](stage2/runs/stage2_action_summary_001.json) and [validation](stage2/runs/stage2_action_validation_001.json) retain the counts and scope.

## 2026-12-17 · Independent scene evaluation

Tasks 2 and 8 yielded 47 and 44 complete expert pairs. The original grounded and tool-span methods had zero paired successes in each seed. The fixed relative controller achieved 1/44, 0/44 and 3/44 on Task 8, with zero on Task 2. Its diagnostic Task 0 performance had already fallen. [Raw results](stage2/runs/stage2_holdout_records_001.jsonl) and [paired statistics](stage2/runs/stage2_holdout_summary_001.json) retain the results.

## 2026-12-17 · Release guard replication

The grounded controller's Task 0 tool paired success without the guard was 9/20, 16/20 and 18/20, compared with 16/20, 20/20 and 18/20 with the guard. First-lift counts were unchanged. The guard effect varied by seed and the Task 1 paired outcome remained zero. [Paired results](stage2/runs/stage2_noguard_summary_002.json).

## 2026-12-17 · Spatial interventions and video review

Fresh context capture and first-goal evaluation completed for identity swaps, joint translations, bowl shifts and visual distractors. The frozen Stage 1 latent policy retained nearest-target agreement on the feasible diagnostic layouts while its absolute target error increased after spatial shifts. Bowl-only shifts retained 12/20 expert pairs. [Spatial results](stage2/SPATIAL_GROUNDING.md) record all tested conditions.

Four short clips were encoded from actual simulator RGB observations. They include a failed Task 1 near-target run. The [video manifest](stage2/VIDEOS.md) records the conditions and hashes.

## 2026-12-17 · Frozen baseline matrix

Completed 28 guarded frozen-policy evaluations across Tasks 0, 1, 2 and 8. All seven Stage 1 interfaces had zero paired successes on Tasks 1, 2 and 8 at seed 7. On Task 0 full text reached 19/20 tool and 20/20 history pairs, and latent reached 18/20 in each. [Raw records and statistics](stage2/runs/stage2_frozen_baseline_summary_001.json) are linked from the [matrix index](stage2/runs/stage2_frozen_baseline_index_001.json). The registered additional baseline seeds are running.

## 2026-12-18 · Stage 2 final evidence

Completed the additional Stage 1 baseline seeds and audited the final closed-loop export. On Task 0 tool pairs, latent reached 18/20, 14/20 and 10/20, full text 19/20, 19/20 and 16/20, and structured 16/20, 20/20 and 19/20. The tool-span candidate reached 16/20, 20/20 and 18/20. The comparison was registered after holdout exposure. No independent-task results selected checkpoints.

The [final export audit](stage2/runs/stage2_closed_loop_audit_001.json) separates physical rollouts from reused scores and duplicate sources. The [Chinese report](stage2/REPORT.zh-CN.md), English report and [decision record](stage2/RESEARCH_DECISIONS.md) summarize the evidence, failed transfers and remaining limitations.

## 2026-12-18 · Stage 2 formal acceptance

The project owner accepted Goal 02 as PASS on 2026-12-18 (Asia/Shanghai). The [acceptance record](stage2/ACCEPTANCE.md) preserves the seven accepted conclusions and their limits. The [public handoff](stage2/RESIDUAL_HANDOFF_PUBLIC.md) links reusable interfaces and artifacts. Private paths and the operational inventory remain in the individual research directory.

The frozen v0.8.2-ablation release and all historical results remain unchanged. Final integrity checks matched the recorded checkpoint and source fingerprints. No new method or large-scale experiment was started.

## 2026-12-19 · Native loop diagnostic

The [CPU parity diagnostic](goal03_language/OFT_NATIVE_LOOP_PARITY_REPORT.md) found one initial-observation mismatch in ten procedural task pairs. Counterbalanced replays did not reproduce the mismatch. The original failure remains recorded, and the trained S1 comparison remains unrun.

## 2026-12-19 · Numeric language handoff

The [constraint comparison](goal03_language/CONSTRAINT_S2_REPORT.md) completed 32 real Fast-RUA generations on symbolic C7/C8 inputs. Both prompts followed the canonical tools, but neither preserved numeric bounds. Two failed import attempts were retained. No trained S1 outcome was measured.

## 2026-12-20 - Goal 03 resource check

The combined project authorization is now 50 GiB. A read-only inventory found no matching locked OpenVLA-OFT large files in the authorized project. The shared filesystem had 6,339,670,016 bytes free at the inventory observation. The user quota query returned ESRCH. Four idle RTX 4090s were eligible at the earlier preflight. No GPU was allocated and no server files were written.

The new guarded evaluation entry point checks the 50 GiB project ceiling and the 50 GiB shared free-space reserve. Its local tests passed with the full suite of 324 tests, 6 skipped. The native pretrained rollout remains blocked by physical space. The prior source and experiment records are unchanged.
Postflight found 5693026304 shared free bytes and 0 eligible idle GPUs. A separate read-only GPU query reported four compute processes. No GPU was started.
The guarded entry point also rejected a checkpoint-sized write in a read-only, network-isolated Linux process. This verifies the refusal path only. No checkpoint was deployed.

## 2026-12-20 - Aligned S2 tool failure review

A read-only review reproduced the [aligned results](goal03_language/PAIRED_ALIGNED_S2_RESULTS_001.json) and [semantic labels](goal03_language/PAIRED_ALIGNED_S2_SEMANTICS_001.json) from the [raw generations](goal03_language/runs/g03_20261219_paired_aligned_readonly_004.jsonl). The existing dependency-aware trace check permits either order for independent C3 lookups.

Across 72 matched outputs per prompt, G+ gained two complete texts and lost none. Both gains were in C3, which moved from 22/24 to 24/24. Both prompts had 44/72 clean traces. Two traces improved and two worsened. Complete text with a clean trace moved from 35/72 to 36/72. The paired difference was +1.39 percentage points with a descriptive four-seed block bootstrap interval of 0 to +4.17 points.

Each prompt had 20 unregistered-tool errors, eight in C1 and twelve in C3. G produced complete text despite errors in 19 of those 20 outputs, and G+ did so in 20 of 20. In C1, another eight outputs per prompt submitted text without the required order lookup and all eight were semantically incorrect. C5 had 24/24 clean traces and 16/24 complete texts for each prompt. A clean trace alone therefore does not establish correct language.

These are guided development cases with post-hoc labels and four shared seeds. The review cannot establish autonomous tool selection or S1 success.

## 2026-12-20 - Read-only tool-template inspection

The initial Fast-RUA prompts for C1, C3 and C5 were rendered with the existing processor, using a synthetic 256 x 256 RGB image, seed 3300461, and both G and G+ prompt variants. The actual CPU-tokenized inputs contained a tool schema block with every registered function name in all six cases. The example placeholder `example_function_name` was also present in all six inputs. Input token counts were 485/510 for C1, 639/664 for C3 and 468/493 for C5, in G/G+ order.

This rules out a missing registered name in the inspected initial inputs. It does not show that the example placeholder caused the observed malformed calls, and it does not cover later tool-return turns or actual model generation. The comparison used synthetic images, so these token counts should not be treated as historical generation lengths.

To reproduce, use the source fingerprints in [the aligned S2 protocol](goal03_language/PAIRED_ALIGNED_S2_PROTOCOL_001.json) and [the context protocol](goal03_language/PAIRED_CONTEXT_PROTOCOL.json), the locally cached Fast-RUA processor and `make_skill_case("pick", family, 0, 3300461)`. Build `initial_messages` with `guided=True` and `submit_tool=True`, register the case tools plus `submit_instruction`, then call `apply_chat_template` with `tokenize=True`, `add_generation_prompt=True`, `return_dict=True`, `return_tensors="pt"` and `enable_thinking=False`. Decode the input IDs without skipping special tokens and inspect the `<tools>` block. The check ran with an offline, read-only filesystem and no GPU or model weights.

## 2026-12-20 - Tool recovery after an unregistered call

In the [aligned raw run](goal03_language/runs/g03_20261219_paired_aligned_readonly_004.jsonl), all 40 unregistered calls occurred at the first tool step. Each prompt had 12 calls named `function` and eight named `function_name`. The same 18 matched cases failed in both prompts, two in G only, two in G+ only, and 50 in neither.

All 40 cases subsequently made the complete expected lookup sequence and submitted an instruction. The [reviewed texts](goal03_language/PAIRED_ALIGNED_S2_SEMANTICS_001.json) marked 19/20 G and 20/20 G+ texts complete. These recovered sequences still fail the original clean-trace criterion because the first error remains part of the trace. The recovery count was computed post hoc by removing only the unregistered entry from a copy of each trace and applying `dependency_clean` in [the existing audit](../src/acaa_goal03/paired_context_failure_audit.py). The source records and official scores are unchanged. This observation does not establish why the first call was malformed or whether the downstream policy can execute the submitted instruction.

## 2026-12-20 - Public synchronization and deployment gate

The Goal 03 research branch was published at [3d4fac5](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/commit/3d4fac5621e356ea84e4edcfb7f7cec9a7519c4e). The public repository and branch were verified and the frozen main reference was unchanged. The full local regression suite ran 324 tests with two skipped and no failures. A history review checked common credential and private-address patterns and the included LIBERO license notice. No model weights were published.

A fresh read-only resource probe found 2,021,912,576 bytes free on the shared filesystem and three eligible idle GPUs at observation time. The combined project usage was 20,267,381,306 bytes. Under the authorized 50 GiB ceiling, after the 1,190,000,000-byte reservation, the calculated project headroom was 32,229,709,894 bytes. The legacy probe also reports a 20 GiB headroom field; the calculation above uses the current authorization.

The locked checkpoint alone requires 15,454,700,101 bytes. Retaining the required 50 GiB shared reserve after that single copy would need at least 67,119,878,725 additional free bytes at this observation, before environment, temporary files or outputs. No download, installation or native S1 rollout was started. The estimate is a lower bound and available space can change.

## 2026-12-20 - Paired input identifiability

The [offline audit](goal03_language/PAIRED_IDENTIFIABILITY_AUDIT_001.json) found 12/12 matched pairs in each of C1, C3 and C5 with identical recorded U inputs, including both camera views, normalized proprioception and current instruction tokens. All 36 pairs have different reference instructions. F and T each produced distinct token inputs for every pair while keeping the recorded visual and proprioceptive inputs fixed. Their text matched the reference in all cases.

For a deterministic exact-reference predictor restricted to the U input, at most one member of each balanced pair can be correct. This is a symbolic identifiability bound. It gives no measured robot success rate and does not establish that F or T can execute the instruction. The 36 pairs share four seeds and three skill templates. Reproduce with `python -B -m acaa_goal03.paired_identifiability --verify research/goal03_language/PAIRED_IDENTIFIABILITY_AUDIT_001.json` with `src` on the Python path.

## 2026-12-20 - Protected OpenVLA launch integration

A launch-chain review found that the read-only checkpoint entry still called the historical storage check. The entry now installs the 50 GiB project and shared-reserve guard in the actual bridge and preflights the selected GPU before creating an overlay. The original bridge and frozen records remain unchanged. Integration tests exercise the real Python call chain with mocked GPU and storage failures and verify that neither overlay nor output is created. This does not validate a loaded 7B model or a GPU rollout.

## 2026-12-20 unprompted tool submission

The [matched S2 comparison](goal03_language/S2_UNGUIDED_SUBMISSION_REPORT.md) completed 48 unguided generations on the four exposed images. Guided versus unguided completion was 44/48 versus 20/48, clean traces 26/48 versus 16/48, and strictly complete text 15/48 versus 2/48. Unguided cases produced no valid lookups. The first SSH launch failed before model execution and is retained in the failure record. These are exploratory text and tool outcomes. Native OpenVLA rollouts remain unrun.

## 2026-12-20 UTC - OpenVLA deployment and rendering diagnosis

[Deployment evidence](goal03_language/OFT_DEPLOYMENT_EVIDENCE_001.md) records verification of all 20 official checkpoint files. The model loaded in pilot 002, but EGL initialization failed before any episode. An isolated NVIDIA EGL probe succeeded with verified physical PCI mapping. The new guarded entry has unit coverage and still requires a real closed-loop test.

## 2026-12-20 UTC - Native OpenVLA paired regression

The [native regression](goal03_language/OFT_NATIVE_REGRESSION_REPORT_001.md) completed 20 matched scene-state pairs. B0 and B1 each succeeded 19/20, with 20/20 trace parity. Both failed task 5 state 1 at the step limit. The raw streams remain private and the sanitized traces and hash manifests are public. The cause of the shared failure remains unknown. Context-language rollouts remain to be evaluated.

## 2026-12-20 UTC - Development language and wording diagnostics

The [development diagnostic](goal03_language/DEVELOPMENT_001_DIAGNOSTICS.md) records four exposed matched layouts, 48 guided Fast-RUA generations, and the U/F/T closed-loop runs. F and T had identical traces in 24 pairs and both timed out in every episode. An eight-episode official-style wording pilot succeeded 5/8. Its four original-target traces match native B1. The alternate targets remain difficult. Additional generated-language and full-context rollouts are in progress. The independent evaluation split remains unopened.

## 2026-12-21 UTC · Goal 03 recovery evidence

The [recovery report](goal03_language/GOAL03_RECOVERY_REPORT.md) records the pinned OpenVLA-OFT regression, real Fast-RUA handoffs and exposed context experiments. Native B0 and B1 each achieved 19/20 with 20/20 trace parity. Standard generated language achieved 1/20 and its post-hoc format control 19/20.

On four development layouts, GC achieved 5/24 and its normalized control 11/24. The normalized control gained six successes and retained seven wrong-goal failures and six timeouts. Drawer normalization achieved 6/6 on one layout. Push achieved 1/6 after normalization, while the explicit alternate-object control timed out. The [selected simulator video](goal03_language/DEMO_VIDEO_001.json) is excluded from all statistics.

The study remains partial for independent transfer. Cross-project exclusion provenance and multi-layout feasibility need further work. The recorded prompts and normalizers were designed on exposed development cases. No hidden-state superiority or new trained method is claimed. The [resource postflight](goal03_language/RESOURCE_GOAL03_POSTFLIGHT_006.json) and [allocation windows](goal03_language/RUN_ALLOCATION_004.json) preserve the resource scope.
