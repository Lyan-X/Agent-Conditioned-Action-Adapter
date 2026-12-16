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
