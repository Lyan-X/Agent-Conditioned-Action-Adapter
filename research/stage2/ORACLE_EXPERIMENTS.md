# Oracle experiments

Compare current-only, full text, structured and latent routes with identity, pixel, 3D position and expert waypoint information. The structured descriptor may already encode relative identity, so audit equivalence before adding a condition. Oracle inputs are evaluator-only diagnostics. Record whether a new policy must be trained and keep the controller fixed where possible.
# Oracle experiments

The planned ladder holds the learned controller fixed while varying the information supplied at the initial observation. Oracle identity provides the correct relative descriptor to the learned visual detector. Oracle pixel provides the true image-space centers and uses the calibrated table plane. Oracle position supplies the true initial target and plate positions.

Oracle waypoint uses the Stage 1 scripted expert phase schedule and the same Cartesian action conversion. It changes the execution rule. Compare guard and no-guard conditions and report approach, lift, transport, release and stable placement. Pixel and position can be nearly equivalent under the fixed-camera plane model.

The structured Stage 1 interface already supplies the relative descriptor. The grounded identity condition adds a visual detector and privileged keypoint supervision. These differences must be reported when interpreting the comparison.


## 2026-12-17 · Execution plan

Use the same learned controller for identity, pixel and position oracles. Identity supplies the intended descriptor to the learned RGB detector. Pixel uses projected true centers reconstructed on the fixed planes. Position supplies the true initial target and plate coordinates. The waypoint oracle uses the scripted phase schedule. Run the guarded ladder on Tasks 0 and 1, with seed 7, and compare the no-guard controls. Report failures by stage. Pixel and position share the camera model and may have little separation.

The scripted waypoint condition changes the controller. The identity condition has privileged descriptor and visual supervision. These differences limit attribution. The full ladder remains in progress.


## 2026-12-17 · Guarded ladder, seed 7

The completed ladder uses 20 scene pairs per task. On Task 0, paired successes were 16/20 for identity, 14/20 for pixel, 15/20 for position and 20/20 for scripted waypoint. On Task 1 the first three conditions each achieved 0/20, while scripted waypoint achieved 20/20.

On Task 1, true initial positions yielded 10/40 successful episodes, 15/40 correct first lifts and 25/40 without a first lift. Scripted waypoints yielded 40/40 for all three success and lift measures. The result isolates a limitation of the learned execution chain under this intervention. The waypoint condition also changes the phase schedule, so it does not identify a single controller defect. The identity and pixel interventions have different supervision and reconstruction assumptions.

See [raw records](runs/stage2_oracle_records_001.jsonl), [index and resource reports](runs/stage2_oracle_index_001.json) and [paired statistics](runs/stage2_oracle_summary_002.json). The no-guard controls are pending.
