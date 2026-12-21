# Agent-Conditioned Action Adapter

## Goal 03 · OpenVLA-OFT and language handoff

The [recovery research report](research/goal03_language/GOAL03_RECOVERY_REPORT.md) and [中文总结](research/goal03_language/GOAL03_RECOVERY_REPORT.zh-CN.md) document the current evidence. The pinned native OpenVLA-OFT and ACAA integration each achieved 19/20 on paired LIBERO-Spatial states, with 20/20 trace parity. Raw generated language achieved 1/20 on the standard tasks. A post-hoc format control achieved 19/20. Context-dependent development results show sensitivity to wording and target selection. Independent transfer and hidden-state superiority remain unverified.

[Task protocols and evidence](research/goal03_language/README.md) · [Native regression](research/goal03_language/OFT_NATIVE_REGRESSION_REPORT_001.md) · [Development results](research/goal03_language/DEVELOPMENT_001_ANALYSIS.json) · [Learning review](research/goal03_language/PERSONAL_LEARNING_REVIEW.md)

The historical Stage 1 and Stage 2 results and releases below remain frozen.

ACAA studies how a learned continuous-action policy can use a robot-use agent's contextualized states after an executed tool return.

[Stage 1 report](FINAL_REPORT.md) · [Paper PDF](paper/Agent-Conditioned-Action-Adapter_stage1.pdf) · [Results](research/STAGE1_RESULTS.md) · [Timeline](research/RESEARCH_TIMELINE.md) · [中文说明](research/README.zh-CN.md)

[Stage 2 diagnostics](research/stage2/STAGE2_GOAL.md) · [Failure attribution](research/stage2/FAILURE_ATTRIBUTION.md) · [Probe results](research/stage2/REPRESENTATION_PROBES.md)

## Stage 2 · Context grounding and transfer

Goal 02 was formally accepted as PASS on 2026-12-18. The [acceptance record](research/stage2/ACCEPTANCE.md) and [public handoff](research/stage2/RESIDUAL_HANDOFF_PUBLIC.md) preserve the frozen scope and limitations.

[English technical report](paper/Agent-Conditioned-Action-Adapter_stage2.pdf) · [中文研究总结](research/stage2/REPORT.zh-CN.md) · [Stage 2 protocol](research/stage2/EXPERIMENT_PROTOCOL.md) · [Reproduction](research/stage2/REPRODUCTION.md)

Stage 2 separates information availability, context use, spatial grounding and execution. The [v0.8.2-ablation release](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.8.2-ablation) contains the final Stage 2 evidence package. The frozen Stage 1 release remains [v0.6.1](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.6.1). The [diagnostic](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.7-diagnostics) and [candidate-method](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.8-method) releases preserve intermediate decisions.

The tool-span readout remained stable under the tested position and archived-note perturbations on Task 0. Its clean-only and last-layer controls matched it. The tool response explicitly contains the target descriptor. The shared learned controller achieved zero paired successes on both independent tasks across three seeds. A relative-coordinate controller achieved 1/44, 0/44 and 3/44 pairs on Task 8 and reduced Task 0 performance.

![Paired transfer results](research/stage2/figures/paired_transfer.svg)

![Context perturbation results](research/stage2/figures/context_robustness.svg)

| Status | Stage 2 evidence |
|---|---|
| Implemented | Audits, probes, paired interventions, oracle ladder, spatial and context benchmarks, candidate controllers |
| Experimentally validated | Controlled target use and stability under the reported tool-span perturbations |
| Failed | Reliable paired transfer on the tested independent layouts |
| Unestablished | General latent superiority, autonomous multi-tool reasoning transfer, real-robot performance |

The experiment uses controlled near/far assignments in LIBERO simulation. The candidate uses privileged geometric supervision, a calibrated camera, an explicit distance rule and a shared release guard. The [failure analysis](research/stage2/FAILURE_ATTRIBUTION.md), [ablation results](research/stage2/ABLATION_STUDIES.md), [novelty audit](research/stage2/NOVELTY_AUDIT.md) and [negative results](research/stage2/NEGATIVE_RESULTS.md) describe these limits.

[Complete statistics](research/stage2/runs/stage2_closed_loop_summary_001.json) · [Run index](research/stage2/runs/stage2_closed_loop_index_001.json) · [Real simulation videos](research/stage2/VIDEOS.md) · [Policy artifacts](research/stage2/POLICY_ARTIFACTS.md)

## Stage 1 background

The same view and instruction can require different actions when a tool assignment or earlier inspection changes. We test a separate learned policy that receives selected frozen Fast-RUA states alongside current RGB and robot state.

Stage 1 used controlled, prompted tool calls in two simulated scene tasks. The first task informed controller development. The second task showed a substantial transfer failure. Stage 2 treats both as diagnostics and also evaluates two separately reserved task layouts.

## Research motivation

Text and structured interfaces are useful ways to pass agent context. The question is when direct contextual representations offer an effective alternative. The comparison includes a generated subgoal and reports the cost of replaying the agent input.

## Core research question

> How can learned continuous-action policies directly leverage the reasoning, memory, and tool-interaction context of general-purpose robot-use agents, without requiring these contexts to be re-encoded as explicit textual subgoals?

The current study tests tool and interaction-history conditioning. Free-form reasoning transfer remains untested.

## Architecture

![Agent handoff and action adapter](research/figures/architecture.svg)

The agent executes a registered tool. Its actual result is replayed through the frozen backbone. The adapter combines selected states with current visual tokens and proprioception. A shared waypoint controller converts the predicted goals into normalized actions.

## Agent-to-policy interface

![Compared information routes](research/figures/interfaces.svg)

The comparison includes current-only, rendered subgoal, generated subgoal, full text, structured fields and four-layer latent states. A last-layer ablation and context swaps test the implementation. [Methods](research/STAGE1_METHODS.md) specify the information and training differences.

## Research hypotheses

| Hypothesis | Stage 1 finding |
|---|---|
| Context grounding | Supported on task 0 under controlled interventions. Task-1 transfer failed. |
| Latent effectiveness | Successful task-0 pairs. Full text had higher observed pair success. |
| Context-dependent manipulation | Both tool and history interventions affected task-0 behavior. |
| Interface efficiency | Latent median was lower than a second generated subgoal and higher than full text. |
| Agent compatibility | The tested frozen parameter, logit and tool-generation regression passed. |

## Related work

ActMem uses latent memory for action conditioning. Unified-RUA integrates tools and continuous trajectories. A planner-to-VLA study examines textual context across policy families. The [method-level review](research/closest_work_analysis/README.md) records overlap with these and other approaches.

## Research roadmap

| Status | Work |
|---|---|
| Proposed | Cached handoff and broader open-world transfer |
| Implemented | Stage 1 interfaces and Stage 2 diagnostic, grounding and evaluation tools |
| Experimentally validated | Controlled Task 0 execution, Stage 2 guarded oracle ladder and diagnostic probes |
| Ongoing | Stage 2 independent evaluation and matched controller comparisons |
| Failed | Stage 1 Task 1 paired transfer and unguarded release, Stage 2 Task 1 learned position control |

## Research timeline

The [first public commit](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/commit/b74ff1cc186e3221397c32abd099b2325c77ca93) appeared on 16 December 2026 at 05:47:29 UTC. The [v0.1-concept release](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.1-concept) preserves the initial concept. The [timeline](research/RESEARCH_TIMELINE.md) and [research log](research/RESEARCH_LOG.md) record subsequent decisions and runs.

## Implementation

The repository contains the agent harness, tool and context capture, trainable adapter, waypoint policy, simulator evaluator and reporting scripts. The [policy archive](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/download/v0.6-comparison/ACAA-stage1-policies.zip) contains seven verified project-trained sidecars. The [export manifest](research/runs/STAGE1_policy_exports.json) records their hashes. External backbone and simulator assets are acquired separately.

## Experimental results

Both assignments must succeed for a pair to count. Each column contains 20 scene pairs.

| Interface | Task 0 tool | Task 0 history | Task 1 tool | Task 1 history |
|---|---:|---:|---:|---:|
| Current only | 0/20 | 0/20 | 0/20 | 0/20 |
| Rendered subgoal | 13/20 | 13/20 | 0/20 | 0/20 |
| Generated subgoal | 15/20 | 17/20 | 0/20 | 0/20 |
| Full text | 19/20 | 20/20 | 0/20 | 0/20 |
| Structured | 16/20 | 16/20 | 0/20 | 0/20 |
| Latent, four layers | 18/20 | 18/20 | 0/20 | 0/20 |
| Latent, last layer | 17/20 | 16/20 | 0/20 | 0/20 |

![Paired success](research/figures/pair_success.svg)

The task-0 latent-minus-text differences were −5 and −10 percentage points. The paired intervals and boundary uncertainty are in the [results](research/STAGE1_RESULTS.md) and [metrics](METRICS.csv). Full text had the highest observed task-0 pair success. Task-1 transfer remains unresolved.

![Live latency breakdown](research/figures/latency_breakdown.svg)

![Training and validation](research/figures/stage1_training.svg)

## Demo videos

[Annotated task-0 comparison](research/videos/comparisons/task0_scene030_interfaces.mp4) · [Annotated task-1 comparison](research/videos/comparisons/task1_scene000_interfaces.mp4) · [All original clips and tool traces](research/VIDEOS.md)

The clips contain actual simulator observations. The annotated panels align rollout starts and hold the final frame of shorter clips. Captions summarize recorded tool calls and returns. The [local dashboard](research/dashboard.html) presents the figures and videos.

## Reproduction instructions

Run the CPU checks from the repository root.

    python -m pip install -e .
    python -m unittest discover -s tests -v

The [reproduction guide](research/REPRODUCTION.md) specifies pinned environments, external assets, collection, training and evaluation. The [v0.6.1 patch](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.6.1) fixes clean-checkout test setup. The scientific results and policy archive remain in v0.6-comparison. The [policy guide](research/POLICY_ARTIFACTS.md) covers loading and hash verification. Use an idle GPU for model jobs and preserve existing run directories.

## Citation

Use [CITATION.cff](CITATION.cff) to cite the corresponding version. Lyan-X is the confirmed public author identifier. No DOI is assigned.

## License

No project-wide license has been selected pending confirmation of licensing authority. Third-party models, software and assets retain their own terms. See [attribution](research/ATTRIBUTION.md).

## Acknowledgments

The experiments use Fast-RUA and LIBERO. Related methods are credited in the [literature review](research/RELATED_WORK.md) and [paper bibliography](paper/references.bib).

## Goal 03 · Independent language baseline

The [Goal 03 study](research/goal03_language/README.md) targets OpenVLA-OFT and evaluates Fast-RUA language controls. The [paired development report](research/goal03_language/PAIRED_CONTEXT_REPORT.md), [aligned S2 results](research/goal03_language/PAIRED_ALIGNED_S2_RESULTS_001.json), and [acceptance report](research/goal03_language/ACCEPTANCE.md) record the evidence. Goal 03 remains partial. Pretrained OpenVLA closed-loop results are unavailable because the shared storage reserve is not met. See the [research log](research/RESEARCH_LOG.md) for the latest check.
