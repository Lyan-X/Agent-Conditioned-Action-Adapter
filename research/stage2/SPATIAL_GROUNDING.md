# Spatial grounding

Live audits verified the relative near/far labels by XY distance to the plate across both tasks. Task 0 target origins occupied x from -0.193 to -0.044 m and y from 0.184 to 0.335 m. Task 1 expanded to x from -0.195 to 0.144 m and y from -0.085 to 0.334 m. Task 1 therefore tests positions outside the Stage 1 training layout.

The [first-waypoint diagnostic](FAILURE_ATTRIBUTION.md) compares predicted goals with the intended and alternate approach goals. Its mean predictions remain near the Task 0 region. A nearest-target score can be misleading when both objects are far from the prediction.

Planned interventions independently vary target identity, object positions, plate position, camera and robot start. Verify physics, target labels and expert reachability after each intervention. A swap of two visually identical bowl identities alone cannot test spatial grounding. Record the effect of changed geometry and of changed context separately.

## 2026-12-17 · Spatial intervention protocol

A one-scene pilot revealed contact with a third object after a naive translation. That attempt remains recorded as a physical failure. The revised protocol screens penetration against other objects before settling and checks the settled displacement and height. It tries fixed offsets in the order specified in the script. No policy outcome is used to choose an offset.

The diagnostic set uses Task 0 scenes 30–49, with identity swaps, a joint translation of bowls and plate, and a shift of bowls relative to the plate. Record every rejected layout and every expert failure. Validate the expert on each accepted target before scoring a policy. These scenes have already informed diagnostics and are ineligible for the independent final test. For latent inputs from the original layout, any use of stale agent states must be labeled explicitly.

The collision-screened run completed the identity-swap cases and then stopped when a reset invalidated the cached simulator handle. The next revision reacquires the handle on each reset. The completed cases and failed run are preserved.

A subsequent diagnostic found that the 0.35 m center bound rejected otherwise stable placements on the 0.8 m table. The revised bound is 0.39 m and retains collision, height, displacement and expert checks. The interrupted run remains preserved. The bound was revised using physical feasibility only, before policy scoring.


## 2026-12-17 · Physically screened spatial interventions

The identity-swap manifest in `runs/stage2_spatial_identity_swap.json` preserves the actual simulator positions, projected points and expert outcomes. The earlier broad translations in `runs/stage2_spatial_v4_translate.json` produced physically valid layouts but only 2/20 complete expert pairs under the 180-step limit. The bowl-only shifts in `runs/stage2_spatial_v4_bowl_shift.json` included eight layouts with no feasible shift. These exclusions and failures remain recorded.

The revised translations use smaller reachability-screened offsets and a 300-step expert budget. The three-scene pilot in `runs/stage2_spatial_v5_pilot.json` produced 6/6 successful expert rollouts. This change was made before evaluating learned policies on the revised layouts. The revised budget limits direct comparison with the earlier expert results.


## 2026-12-17 · Revised translation verification

The full revised translation run produced 20/20 physically valid layouts and 20/20 complete expert pairs with a 300-step budget. The smaller offsets and longer budget were chosen from expert feasibility checks before evaluating learned policies on those layouts. The manifest is retained on the research server pending export. Fresh tool calls will supply contexts for spatial policy tests. Identity swaps, bowl-only shifts and translations are reported separately.

## 2026-12-17 · Spatial policy comparisons

Fresh tool calls were captured for each transformed scene. The policy was evaluated at the initial observation. Identity swaps preserved the two visible bowl locations while exchanging object identities. The revised translation had 20/20 complete expert pairs. Bowl-only shifts retained 12/20 feasible pairs. The visual distractor had 20/20 feasible pairs. These results measure the first goal estimate and do not measure closed-loop success.

| Intervention | Feasible pairs | Stage 1 latent nearest target | Mean target XY error | Grounded readout nearest target |
|---|---:|---:|---:|---:|
| Identity swap | 20/20 | 40/40 | 0.0111 m | 40/40 |
| Joint translation | 20/20 | 40/40 | 0.0352 m | 40/40 |
| Bowl-only shift | 12/20 | 24/24 | 0.0694 m | 24/24 |
| Visual distractor | 20/20 | 40/40 | 0.0147 m | 40/40 |

On these layouts, the frozen Stage 1 latent policy had larger absolute errors after translation and bowl-only shift. Nearest-target agreement remained high. Paired context swaps produced 0 correct nearest targets in each of these conditions. This supports context dependence at the initial step and leaves the cause of the closed-loop transfer failure open. The grounded readout uses privileged geometric supervision. The two bowls share appearance, so identity swaps alone cannot test semantic identity recognition.

[Identity swap](runs/stage2_spatial_policy_identity_swap_001.json) · [Translation](runs/stage2_spatial_policy_translate_001.json) · [Bowl shift](runs/stage2_spatial_policy_bowl_shift_001.json) · [Visual distractor](runs/stage2_spatial_policy_visual_001.json) · [Physical identity audit](runs/stage2_spatial_identity_v5_001.json) · [Visual layout](runs/stage2_visual_layout_001.json)

## 2026-12-17 · Response to physical displacement

A matched reanalysis compares initial predicted target displacement with the actual displacement of the same physical bowl. It retains only assignments whose target identity remains unchanged after the intervention. The original waypoint offset is removed before comparison. A projected gain of 1 means the prediction follows the full displacement along its direction. A gain of 0 means no displacement along that direction.

For Task 0 tool contexts, the frozen latent policy's mean scene gain was 0.146 with a 95% scene-bootstrap interval of [0.108, 0.184] under joint translation, and 0.069 [0.031, 0.109] under bowl-only shift. These used 20 and 12 feasible scenes respectively. The mean displacement errors were 0.037 m and 0.073 m. High nearest-target agreement can coexist with a small response to actual movement.

The observations and freshly captured tool context both change across layouts. This analysis supports limited spatial responsiveness under these interventions. It does not identify a unique cause of Task 1 failure or establish a general geometric model.

[Translation response](runs/stage2_spatial_response_translate_001.json) · [Bowl-shift response](runs/stage2_spatial_response_bowl_shift_001.json)
