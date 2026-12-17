# Failure attribution

## Audit on 2026-12-17

The frozen manifests contain 100 Task 0 demonstrations in 50 scene pairs and 48 Task 1 attempts in 24 scene pairs. Four Task 1 expert attempts failed. The cached feature audit found no recorded mapping, pairing, action recovery, token span or finite-value violations. A live simulator reset reproduced the recorded image hashes and target mappings for 100 Task 0 and 48 Task 1 object records. Both tasks had visible segmentation for all audited objects.

The camera projection agrees most closely with the vertically flipped raw segmentation centroid, at mean distances of 5.17 and 5.36 pixels in the 128-pixel render. The observation rotates the raw render by 180 degrees. Projected coordinates therefore require a horizontal flip to match the observation. Object origins and visible mask centroids can differ. The projection audit does not establish subpixel localization accuracy.

## First waypoint

The frozen latent policy's nearest-target first waypoint was correct for 40/40 Task 0 tool episodes and 20/40 Task 1 tool episodes. Mean target XY error was 0.0110 m and 0.2985 m respectively. The structured and text policies also reached 20/40 on Task 1, with mean errors around 0.295 m. Swapping context changed the Task 1 latent mean error to 0.2244 m. These are offline first-waypoint measurements using real recorded initial observations and simulator positions for scoring. They do not establish full closed-loop success.

The Task 1 latent mean predicted goal was approximately (-0.133, 0.310, 1.021) m. The mean intended approach goal was (-0.021, 0.164, 1.018) m. The Task 0 mean prediction was (-0.123, 0.304, 1.020) m. The similar predicted means support a spatial shortcut hypothesis. They leave visual perception, semantic binding and controller behavior as possible contributing factors.

See the [Task 0 audit](runs/stage2_audit_t0_20261217_001.json), [Task 1 audit](runs/stage2_audit_t1_20261217_001.json), [Task 0 scene audit](runs/stage2_scene_t0_20261217_003.json), [Task 1 scene audit](runs/stage2_scene_t1_20261217_001.json), [Task 0 waypoint measurements](runs/stage2_grounding_t0_20261217_001.json) and [Task 1 waypoint measurements](runs/stage2_grounding_t1_20261217_001.json).

Next, compare privileged target positions with image-grounded positions under a shared controller and intervene on object locations. Preserve ambiguous failures.

## Detailed trace protocol

For Task 1 the frozen latent policy is evaluated with and without the guard using per-step traces. Each trace records the initial target world and projected image position, the expert first action, predicted waypoints, proposed and executed actions, proprioception and evaluation-only object positions. The trace labels first approach, gripper close, detected lift and target lift. Its final category describes the observed stopping stage. A wrong waypoint or missing lift can have several causes. Use the oracle and spatial interventions to investigate those causes.

## Detailed trace protocol

For Task 1 the frozen latent policy is evaluated with and without the guard using per-step traces. Each trace records the initial target world and projected image position, the expert first action, predicted waypoints, proposed and executed actions, proprioception and evaluation-only object positions. The trace labels first approach, gripper close, detected lift and target lift. Its final category describes the observed stopping stage. A wrong waypoint or missing lift can have several causes. Use the oracle and spatial interventions to investigate those causes.


## 2026-12-17 · Oracle evidence

The guarded Task 1 position oracle produced 10/40 successful episodes and 0/20 successful pairs, even with the true initial target and plate positions. The scripted waypoint oracle produced 40/40 episodes and 20/20 pairs. The learned controller and its state distribution therefore require investigation alongside visual binding. This comparison changes the execution schedule and does not uniquely identify the cause. See [the full ladder](ORACLE_EXPERIMENTS.md).


## 2026-12-17 · Task 1 no-guard traces

The frozen Stage 1 latent policy produced 20/40 nearest-target first waypoints in both tool and history conditions. Mean target XY errors were 0.2985 m and 0.2964 m respectively. Under no guard, each family had 20/40 without target approach and 15/40 with a wrong first lift. The tool family had 4/40 transport without release and 1/40 success. The history family had 5/40 transport without release and no successes.

These categories describe observed stages. A missing approach can reflect an incorrect target, visual binding or execution. The true-position and scripted-waypoint interventions provide additional evidence. The [trace summary](runs/stage2_execution_trace_summary_001.json) contains episode-level values. The full traces are in [compressed JSONL](runs/stage2_execution_traces_001.jsonl.gz) and their uncompressed SHA-256 is in the [index](runs/stage2_execution_diagnostic_index_001.json).

## 2026-12-17 · Independent task results

The preregistered Task 2 and Task 8 evaluations retained 47/50 and 44/50 complete expert pairs. The audit found no exact image overlaps with diagnostic scenes or between these two holdouts. The original grounded controller and tool-span readout achieved 0 paired successes for each of the three seeds on both tasks. Task 8 nevertheless had a mean 40.9% single-episode success and 45.8% correct first lifts. This gap requires reporting both assignments.

The true-position oracle also had 0 paired successes for each seed on both tasks. The Task 2 oracle had no correct first lifts across the evaluated seeds. Task 8 had a mean 46.2% correct first-lift rate. The fixed relative controller produced 1/44, 0/44 and 3/44 successful Task 8 pairs. Its true-position version produced 0/44, 0/44 and 2/44. The Task 2 paired results remained zero. These interventions implicate execution and layout sensitivity while leaving their individual causes unresolved.

[Holdout index](runs/stage2_holdout_index_001.json) · [Raw outcomes](runs/stage2_holdout_records_001.jsonl) · [Paired statistics](runs/stage2_holdout_summary_001.json) · [Audit](runs/stage2_holdout_audit_001.json)

## 2026-12-17 · Why the swapped Task 1 episodes scored higher

Reanalysis of the published normal and swapped Stage 1 latent rollouts uses the same checkpoint and matched scene, family and assignment. In each family the normal run had 5/40 successes, 5 correct first lifts, 15 wrong first lifts and 20 without a detected lift. The swapped run had 15/40 successes, 15 correct first lifts, 5 wrong first lifts and 20 without a detected lift. Both conditions had 0/20 paired successes.

For all 80 assignments across both families, the swapped first action exactly matched the opposite assignment's normal first action. The swapped success flag matched that opposite normal run's wrong-target success flag, and the first-lift labels reversed when a lift occurred. The paired scene bootstrap difference in episode success was +25 percentage points with a 95% interval of +5 to +40 points in each family. The families share scenes and the checkpoint has one training seed.

This shows how swapping the input can score better on one assignment when the original policy often selects the other target. It leaves the reason for the policy's incorrect spatial behavior unresolved. The first-action match and outcome checks do not prove that all later states match. The true-position oracle and spatial tests provide separate evidence about execution and layout sensitivity.

[Analysis](runs/stage2_swap_analysis_001.json) · [Normal source](../runs/STAGE1_G14_t1_latent_rollouts.json) · [Swapped source](../runs/STAGE1_G15_t1_latent_swap_rollouts.json)
