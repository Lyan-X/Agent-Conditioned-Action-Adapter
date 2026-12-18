# Privileged physical process probe

## Scope and protocol

The [initial protocol](PROCESS_CPU_PROTOCOL.json) fixed two procedural development seeds and two variants for each of C7 and C8. The derived pick-and-place task uses the same restored initial state for each variant. No official initial-state file, camera, GPU or learned policy was used. A privileged controller reads simulator object positions and sends ordinary robot actions.

C7 changes the requested lift height by 0.14 m or 0.22 m relative to the higher of the starting object and destination. The end-effector must remain in a 0.05 m wide vertical band during grasped transport. C8 changes a 0.05 m by 0.05 m exclusion rectangle and the detour direction. The rectangle is derived from privileged geometry. It is checked at each recorded control step while the grasp proxy is active. These checks can miss violations between control steps.

## Results and failures

| Condition | Complete episodes | Paired success |
|---|---:|---:|
| C7, original controller | 4/4 | 2/2 |
| C8, original controller | 2/4 | 0/2 |
| C8, wider via tolerance, observed seeds | 4/4 | 2/2 |
| C8, wider via tolerance, new development seeds | 2/4 | 1/2 |

Both original C8 failures timed out at the via point while still grasping. The [instrumented repeat](PROCESS_CPU_DIAG_PROTOCOL.json) reproduced the two end-effector trajectories exactly. The final pre-step distances were 0.0167 m and 0.0260 m, above the 0.012 m transition tolerance. The [intervention](PROCESS_CPU_V3_PROTOCOL.json) changed that tolerance to 0.030 m. Both previously failing variants then completed. The two failures on new development seed 3300453 occurred at grasp closure. Their route constraints were never evaluable. The other new seed completed both variants.

The wider tolerance can cut a corner. Route checks therefore remain part of success. The new seeds have no original-controller comparison and do not establish a general improvement. These are development-only observations. Complete historical exclusions and independent physical feasibility checks remain outstanding.

[Baseline scores](PROCESS_CPU_RESULTS.json) · [Three-run comparison](PROCESS_CPU_COMPARISON.json) · [Baseline steps](runs/g03_20261219_physical_process_001.jsonl) · [Diagnostic steps](runs/g03_20261219_physical_process_diag_002.jsonl) · [Intervention steps](runs/g03_20261219_physical_process_v3_001.jsonl)

These results test scripted physical feasibility and process scoring. They do not measure Fast-RUA, OpenVLA, language-interface performance or formal held-out generalization.
