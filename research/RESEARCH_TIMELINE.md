# ACAA research timeline

## 2026-12-16 · Concept v0.1

The initial proposal and public summary were recorded on December 16. GitHub reports the [first public repository commit](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/commit/b74ff1cc186e3221397c32abd099b2325c77ca93) at 05:47:29 UTC (13:47:29 in Shanghai).

- [Concept](CONCEPT_V0.1.md) documents the shift from accelerating motion decoding to testing the handoff after a tool result.
- [Protocol](EXPERIMENT_PROTOCOL.md) defines matched trials and the comparison with text and structured fields.
- Next milestone — capture a tool return and its corresponding hidden states in a working agent, then test a counterfactual swap.

This entry documents a proposal. No ACAA training or closed-loop measurements are reported. Future entries should link the corresponding code revision, protocol, run identifiers and outcomes, including unsuccessful attempts.


## 2026-12-16 · Public release and compatibility

- The [v0.1-concept release](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.1-concept) was published at 05:50:28 UTC. Its tag and the first public commit remain unchanged.
- G1_20261216_008 passed a prompted native Fast-RUA tool call and post-return hidden-state extraction. [Run report](runs/G1_20261216_008.json). The public commit introducing this entry contains the corresponding code.
- Scripted grasp diagnostics are ongoing. No learned manipulation result is claimed.

## 2026-12-16 · Architecture, benchmark and training

- [v0.2-architecture](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.2-architecture) records the architecture and single-call compatibility gate. Its tag points to [609aa17](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/commit/609aa17adf836fbd6104c4c4dc5105a8524bedee).
- G3_20261216_002 collected 100 successful scripted demonstrations from 50 paired scenes.
- G4_20261216_002 captured 200 executed tool and history contexts. [Aggregate and pair audits](runs/G3_G4_20261216_summary.json).
- G5_20261216_002 trained four interfaces and saved validation-selected checkpoints. [Training report](runs/G5_20261216_002_training.json).
- G6pilot_20261216 evaluated one held-out scene. All 16 episodes failed. Further control diagnosis is ongoing.

## 2026-12-16 · Stable control and interface audit

- G7 and G7sub trained waypoint policies. The shared release controller passed the initial validation pilot after unguarded latent release failed.
- G8 and G9 added task 1 with 20 complete scene pairs per family after four expert failures. G10 captured irrelevant tool metadata for the task-0 test contexts.
- G11_002 measured live observation-to-action times and verified the frozen agent route. The earlier G11_001 report assembly failed.
- G12 completed the six-scene validation comparison. G13 trained a last-layer ablation. The fixed two-task test matrix follows.

## 2026-12-17 · Fixed primary evaluation

The 18 primary jobs completed. [Task 0](runs/PRIMARY_task0.json) and [task 1](runs/PRIMARY_task1.json) record paired outcomes. The latent policy achieved 18 of 20 pairs in each task-0 family. No primary arm completed a task-1 pair. The generated-subgoal comparison and final report remain in progress.

## 2026-12-17 · Stage 1 comparison and report

The generated-subgoal evaluation and offline diagnostics completed. [Stage 1 results](STAGE1_RESULTS.md) compare seven interfaces and controls across two scene tasks. The four-layer policy achieved 18/20 task-0 pairs in each family. No interface completed a task-1 pair.

The [technical report](../FINAL_REPORT.md), [reproduction guide](REPRODUCTION.md), [recordings](VIDEOS.md) and [export manifest](runs/STAGE1_policy_exports.json) document the evidence and limitations. The [next research decision](../NEXT_RESEARCH_DECISION.md) proposes new held-out tasks and multiple seeds. Stage 1 is ready for user review.

## 2026-12-17 · Closed-loop release

[v0.5-closed-loop](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.5-closed-loop) was published at 2026-12-16 17:46:25 UTC, or 2026-12-17 01:46:25 in Shanghai. Its [tagged commit](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/commit/6903469103b7669126bd38b1c1a0705d08cd6711) preserves the primary episode records, control outcomes and actual simulator recordings. The original concept release remains unchanged.

## 2026-12-17 · Comparison release and CI audit

[v0.6-comparison](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.6-comparison) was published at 2026-12-16 17:54:23 UTC. Its [tagged commit](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/commit/0782ec41da3750b28f91869e226677b175887ed9) includes the report and frozen evidence. The release asset digest matched the local policy archive.

The [first CI run](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/actions/runs/49864983237) passed disclosure and checksum checks but exposed a test dependency on an untracked output directory. The test now uses a system temporary directory. The original release and scientific evidence remain unchanged.

## 2026-12-17 · Clean-checkout verification

[v0.6.1](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.6.1) was published at 2026-12-16 18:00:46 UTC. It fixes temporary-directory assumptions in the checkpoint and export tests. The [public CI run](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/actions/runs/49865954795) passed the content scan, 78-file checksum verification and all 35 tests. The v0.6-comparison report and policy archive remain unchanged.

## 2026-12-17 · Stage 2 diagnostic audit

Stage 2 began from the accepted v0.6.1 baseline. Recorded and live scene checks found no target mapping discrepancies across 74 resets. [Frozen probes](stage2/REPRESENTATION_PROBES.md) decoded relative target descriptions on both tasks. [First-waypoint diagnostics](stage2/FAILURE_ATTRIBUTION.md) found large Task 1 spatial errors in latent, text and structured policies. The current evidence motivates spatial grounding and controller interventions. [Research decisions](stage2/RESEARCH_DECISIONS.md) record remaining uncertainties and the next experiments.

## 2026-12-17 · Stage 2 protocol and implementation

The [prospective protocol](stage2/EXPERIMENT_PROTOCOL.md) reserves new LIBERO-Spatial layouts before collecting their outcomes. The candidate uses a shared visual keypoint detector and learned controller with a clean or nuisance-trained context readout. The [oracle ladder](stage2/ORACLE_EXPERIMENTS.md) specifies which inputs are privileged. No candidate result is claimed yet.

Spatial pilots exposed collision and simulator-reset issues. The revised collector screens collisions, checks settled positions and validates the expert. [Spatial protocol](stage2/SPATIAL_GROUNDING.md) retains the changes and exclusions. The new projection and controller tests passed on CPU.


## 2026-12-17 · Stage 2 diagnostics and candidate

- Completed paired layer and token interventions on the frozen Stage 1 policy.
- Captured seven controlled context perturbations on Tasks 0 and 1.
- Trained three seeds of the grounded candidate and its clean-readout ablation.
- Recorded the spatial translation failure, revised physical screening and three-scene expert pilot.
- Began independent-layout collection and closed-loop evaluation preparation.


## 2026-12-17 · Stage 2 evaluation preparation

- Verified all seven frozen Stage 1 sidecars against the published manifest.
- Validated 20/20 revised translated scene pairs with the scripted expert.
- Registered the closed-loop matrix, exact-image overlap audit and trajectory reuse rule.
- Started independent Task 2 and Task 8 scene collection.

## 2026-12-17 · Independent evaluation

- Audited the two fixed holdouts and preserved the 9 incomplete expert pairs.
- Matched direct and materialized outcomes in a four-episode pilot.
- Launched the formal oracle, grounded and controller matrices.


## 2026-12-17 · Guarded oracle results

- Completed the eight guarded oracle conditions and exported paired records and resource summaries.
- Registered and tested tool-return-span readouts on diagnostic tasks.
- Continued three-seed grounded and no-guard evaluation.


## 2026-12-17 · Three-seed diagnostic context results

- Completed guarded physical rollouts for the fixed tasks and seeds.
- Exported diagnostic Tasks 0 and 1 with paired context and nuisance conditions.
- Found that the paired consistency loss failed to preserve performance under a new context position.

## 2026-12-17 · Stage 2 diagnostic milestone

Completed the controlled context, spatial and execution diagnostics. The tool-span readout was stable under selected perturbations. Independent-layout paired transfer remained poor. The [v0.7 diagnostic record](stage2/releases/v0.7-diagnostics.md) preserves the results and limitations. The full baseline comparison and final report are in progress.

## 2026-12-18 · Stage 2 report prepared

Completed the replicated Stage 1 baseline comparison and final export audit. Prepared the [Stage 2 research report](stage2/REPORT.zh-CN.md), [English technical report](../paper/Agent-Conditioned-Action-Adapter_stage2.pdf) and [reproduction guide](stage2/REPRODUCTION.md). The candidate did not demonstrate reliable transfer to the independent layouts. User acceptance remains pending.

## 2026-12-18 · Stage 2 accepted and frozen

The project owner accepted [Goal 02](stage2/ACCEPTANCE.md) as PASS and froze [v0.8.2-ablation](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.8.2-ablation). The [sanitized handoff](stage2/RESIDUAL_HANDOFF_PUBLIC.md) records reuse boundaries and scene exposure. The original project enters maintenance and independent review.

## 2026-12-19 · Native loop parity audit

Added [CPU loop parity evidence](goal03_language/OFT_NATIVE_LOOP_PARITY_REPORT.md) and a strict offline B0/B1 audit. The initial 9/10 result remains the registered smoke outcome.

## 2026-12-19 · Constraint-language evidence

Completed the [paired language diagnostic](goal03_language/CONSTRAINT_S2_REPORT.md) with a read-only runtime compatibility fix. The stronger prompt did not recover numeric constraints in the tested templates. The full OpenVLA-OFT deployment remains blocked by quota and physical capacity.

## 2026-12-20 - Goal 03 public research sync

The [Goal 03 research branch](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/tree/research/acaa-g03-language-v2) was synchronized without changing main or the frozen releases. The [research log](RESEARCH_LOG.md) records the aligned S2 tool recovery analysis and the latest storage gate. The pretrained S1 evaluation remains unrun.

## 2026-12-20 - Unprompted S2 tool comparison

The [matched comparison](goal03_language/S2_UNGUIDED_SUBMISSION_REPORT.md) preserves 48 new unguided generations and a failed pre-model launch. Native S1 evaluation remains unrun.

## 2026-12-20 UTC - OpenVLA deployment

Official checkpoint verification completed. The first two native pilots stopped before episodes. A small NVIDIA EGL probe passed. See [deployment evidence](goal03_language/OFT_DEPLOYMENT_EVIDENCE_001.md) for the scope and limits.

## 2026-12-20 UTC - Native OpenVLA regression

Completed the official 10-task, two-state B0/B1 regression and the [paired audit](goal03_language/OFT_NATIVE_REGRESSION_REPORT_001.md). Both arms achieved 19/20 and matched on all 20 traces.

## 2026-12-20 UTC - Development language diagnostics

Completed [matched development capture and wording pilot](goal03_language/DEVELOPMENT_001_DIAGNOSTICS.md). The official wording pilot succeeded 5/8 and exposed a target-variant failure. Generated-language replay remains in progress.

## 2026-12-21 UTC · Goal 03 language and cross-skill diagnostics

[Native regression](goal03_language/OFT_NATIVE_REGRESSION_REPORT_001.md) reached 19/20 in both arms. [Language and context evidence](goal03_language/GOAL03_RECOVERY_REPORT.md) records the standard, pick-and-place, drawer and push conditions. The post-hoc GC format control reached 11/24 on four exposed layouts. The selected [simulator demonstration](goal03_language/DEMO_VIDEO_001.json) is excluded from the study statistics. Independent transfer remains unverified.
