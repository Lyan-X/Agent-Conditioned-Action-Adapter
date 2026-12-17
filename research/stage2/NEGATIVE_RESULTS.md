# Negative results

Record failed runs, exclusion reasons, unsupported hypotheses and remaining confounders here. Stage 1 failures remain in the [original record](../NEGATIVE_RESULTS.md).


## 2026-12-17 · Recorded limitations

The broad spatial translation pilot failed to yield a reliable expert upper bound at 180 steps. The smaller-offset pilot also used a longer budget, so the separate contribution of each change remains unresolved.

Paired nuisance training on metadata and formatting did not generalize to all held-out perturbations. Moving irrelevant text to the end reduced target selection, and an archived object note disrupted both clean and invariant readouts. The offline evaluation does not establish closed-loop performance. A one-scene candidate pilot succeeded in all four assignments, while an oracle-position pilot succeeded in one of two. These small pilots cannot establish a method advantage.


## 2026-12-17 · Execution and nuisance failures

The learned position controller failed to complete Task 1 pairs even with true positions. Scripted waypoints succeeded on all 20 pairs. The position intervention leaves the learned execution schedule in place. Its failure does not establish that the visual detector or Agent was solely responsible.

The clean and consistency readouts both failed the archived object-note perturbation on Task 0. The consistency readout also degraded under the position perturbation. The tool-span readout matches a simpler clean-only readout in the diagnostic decoding test. Its explicit descriptor is available in the selected tool response.

The no-guard frozen Stage 1 latent policy reached only 1/40 tool episodes on Task 0 despite 39/40 correct first lifts. Task 1 no-guard traces show frequent missing approaches and wrong first lifts. Guarded and no-guard conditions for the grounded controller are reported separately. [Execution statistics](runs/stage2_execution_diagnostic_summary_001.json)

## 2026-12-17 · Relative controller

Removing absolute horizontal coordinates made the controller's input translation invariant and worsened Task 0 tool paired success by 53.3 percentage points. The position oracle also worsened by 45.0 points. Task 1 paired success stayed at zero across all three seeds. This experiment changes the controller parameterization and does not isolate the physical cause of the failure. [Diagnostic statistics](runs/stage2_relative_diag_summary_001.json).

## 2026-12-17 · Independent layout transfer

The original grounded and tool-span systems achieved no paired successes on Tasks 2 or 8 across the three seeds. The relative controller achieved only 4 successful Task 8 seed-scene pairs out of 132 and none on Task 2. The three seeds share 44 Task 8 scenes. The result is small and does not offset the diagnostic Task 0 decline. The true-position control also largely failed.

Three Task 2 scenes and six Task 8 scenes lacked complete expert pairs. The holdout uses controlled near/far assignments in new scene layouts. The original LIBERO language goals remain outside the study. [Holdout results](runs/stage2_holdout_summary_001.json).

## 2026-12-17 · Release guard sensitivity

The grounded no-guard Task 0 tool result varied across seeds. Its mean paired success decreased by 18.3 percentage points with a crossed interval reaching zero. This differs from the much larger drop of the frozen Stage 1 latent policy. The new controller still uses the guard in the primary results and its independent-layout paired transfer remained poor. [Raw comparison](runs/stage2_noguard_records_002.jsonl).

## Final assessment

The three-seed comparison did not establish superiority over full text or structured context. The tool-span candidate needs a known response span containing the explicit descriptor. The relative controller's small Task 8 gain did not transfer reliably and came with a substantial Task 0 decline. All zero-success conditions retain finite-sample uncertainty. See the [complete report](REPORT.zh-CN.md) and [raw records](runs/stage2_closed_loop_records_001.jsonl).
