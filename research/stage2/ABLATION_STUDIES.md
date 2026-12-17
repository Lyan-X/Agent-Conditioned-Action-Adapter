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
