# Ablation studies

Plan matched comparisons for each selected component and report training seeds, parameters, compute, context access and controller settings. Include a shared guard, no guard and a learned release condition where feasible. Preserve negative results.


## 2026-12-17 · Planned matched comparisons

The primary ablation compares the clean and paired-consistency context readouts with the same visual detector and learned controller for seeds 7, 19 and 31. The frozen text-only pretrained encoder supplies a further matched readout baseline. Compare each with the frozen Stage 1 interfaces, whose architectures and training differ.

Evaluate the same checkpoints with and without the Release Guard. Compare the learned gripper prediction with the scripted waypoint control. Report target selection and stable placement separately. The actual results will determine whether the consistency loss helps.


## 2026-12-17 · Context ablation

The clean and paired-consistency readouts matched at 90.0% Task 0 tool paired success under clean inputs. The paired objective performed worse under the unseen position perturbation, 26.7% versus 90.0%. Both failed the archived object note. Task 1 paired success was zero for both. These are crossed seed and scene means. The full [diagnostic statistics](runs/stage2_diagnostic_guard_summary_001.json) include per-seed counts and intervals.


## 2026-12-17 · Release control, initial seed

For the grounded Task 0 tool condition at seed 7, removing the guard changed paired success from 16/20 to 9/20 and episode success from 36/40 to 26/40. Correct first lifts remained 39/40. The paired difference was -35 percentage points with a 95% scene bootstrap interval from -55 to -15 points.

For Task 1, paired success remained 0/20 and episode success changed from 11/40 to 5/40. This comparison uses the learned gripper prediction without the guard. Additional seeds are running. The [diagnostic export](runs/stage2_execution_diagnostic_summary_001.json) records stage measures and matched differences.

## 2026-12-17 · Release guard across three seeds

For the Task 0 tool family, the final-token paired readout achieved 16/20, 20/20 and 18/20 successful pairs with the guard. Without it, the counts were 9/20, 16/20 and 18/20. The mean difference was -18.3 percentage points with a crossed bootstrap interval of -43.3 to 0.0 points. Correct first lifts were 39/40, 40/40 and 39/40 in both conditions.

The new grounded controller is less dependent on the guard in these runs than the frozen Stage 1 latent policy, which reached 1/40 Task 0 tool episodes without it. The controller and training differ, so this comparison does not isolate a single architectural cause. Both guard conditions had zero paired successes on Task 1 across the three seeds. [Three-seed results](runs/stage2_noguard_summary_002.json) and [raw records](runs/stage2_noguard_records_002.jsonl) include the stage metrics.

## Final multi-seed comparison

The original Stage 1 latent, full-text and structured policies were replicated at seeds 19 and 31 after holdout exposure using the original training recipe. The comparison is a post hoc fairness check. All three policies had zero paired successes on Tasks 1, 2 and 8 for each seed. The [complete summary](runs/stage2_closed_loop_summary_001.json) records per-seed counts, crossed intervals and conditional Wilson intervals.
