# Paired context and cross-skill development study

## Scope

This study extends the earlier single-scene S2 diagnostic to four procedural seeds per skill. Pick-and-place, drawer opening and plate pushing each have two mutually exclusive native goals. C1 uses an explicit order, C3 uses dependent lookups, and C5 uses a history correction. These are development fixtures. No official initialization file or sealed evaluation scene was opened.

The two variants within each skill and seed share the restored simulator state, stabilized simulator state, RGB pixels and proprioception. All 12 pairs passed these checks. Four distinct RGB frames were captured per skill. Seeds are shared across skills, so the 12 pairs do not establish 12 independent samples of a common task. [Capture manifest](figures/paired_context_capture_001/capture.jsonl) · [Protocol](PAIRED_CONTEXT_PROTOCOL.json)

## Physical feasibility

The privileged controllers read simulator state and issue ordinary robot actions. They are not OpenVLA, F, T, G or C policies. All 24 attempts are retained.

| Skill | Successful episodes | Both goals successful | Failures |
|---|---:|---:|---|
| Pick and place | 6/8 | 3/4 pairs | Two grasp closure failures |
| Drawer opening | 8/8 | 4/4 pairs | None |
| Push | 4/8 | 2/4 pairs | Two hover and two push timeouts |

Success follows the frozen controller criteria, including release or retreat where applicable. The sum of per-episode wall times was 478.2 seconds and CPU time was 120.2 seconds. These include environment setup. [Raw physics](runs/g03_20261219_paired_context_physics_001.jsonl) · [Summary](PAIRED_CONTEXT_RESULTS.json)

## Real Fast-RUA text and tools

G and G+ used the same frozen Fast-RUA-4B-SFT, greedy bfloat16 decoding, registered local tools, prompted tool guidance and a text submission tool. This scaffold evaluates guided tool use. It does not measure autonomous tool discovery. Each generation used the captured frame, the visible instruction and the relevant history or tools. Reference answers were used only for scoring.

| Arm | Complete text P | Ambiguous A | Incorrect F | Clean tool trace | P and clean |
|---|---:|---:|---:|---:|---:|
| G | 51/72 | 3/72 | 18/72 | 38/72 | 26/72 |
| G+ | 51/72 | 0/72 | 21/72 | 44/72 | 31/72 |

A clean trace requires the correct calls and arguments, correct tool results, no errors and an accepted submission. Allowing the two independent C3 lookups in either order did not change these counts. G recorded 26 unregistered-tool errors and G+ recorded 20. Some outputs recovered after an invalid call. Text labels were assigned after observing outputs using the fixed P/A/F rubric. P accepts explicit move-to wording when the target and destination are correct.

Both variants were textually complete in 21/36 G pairs and 19/36 G+ pairs. Requiring a clean trace as well gives 9/36 for each arm. Across the 72 matched outputs, G+ gained three P labels and lost three. Wrong targets and destinations were concentrated in the push fixtures. Some region names have no visible marker. These observations do not show that the image caused the errors.

[Raw S2](runs/g03_20261219_paired_context_s2_001.jsonl) · [Semantic labels](PAIRED_CONTEXT_SEMANTICS.json) · [Failure audit](PAIRED_CONTEXT_FAILURE_AUDIT.json)

## Language controls

[Deterministic controls](PAIRED_LANGUAGE_CONTROLS.json) contain U, F, T and C for all 72 distinct context cases. T uses the visible tool fields or the latest history correction. It matches the reference in 72/72 cases by construction. C preserves the user instruction, history and actual registered tool returns. No S1 was run on these texts. T and F matching therefore supplies a strong text control without establishing equal robot performance.

## Complete-instruction control

The first two seeds in the original fixed order were selected after the earlier results were available. This is an exploratory matched follow-up. The new protocol and code were committed before the follow-up run. The complete user instruction replaced the short instruction while images, tools, history, model and generation settings were held fixed.

| Condition | G text P | G+ text P | G P and clean | G+ P and clean |
|---|---:|---:|---:|---:|
| Short instruction | 25/36 | 25/36 | 14/36 | 15/36 |
| Complete instruction | 32/36 | 33/36 | 20/36 | 21/36 |

The short instruction contains no explicit target and destination, while the complete instruction supplies both by construction. At the text level, G's gain over the input is 25/36 in the short condition and minus 4/36 in the complete condition. G+ gives 25/36 and minus 3/36. These differences measure textual completeness only. They do not estimate manipulation gains. The shared two seeds and repeated templates limit generalization.

[Raw matched S2](runs/g03_20261219_sufficient_context_s2_001.jsonl) · [Protocol](SUFFICIENT_CONTEXT_PROTOCOL.json) · [Labels](SUFFICIENT_CONTEXT_SEMANTICS.json) · [Matched results](SUFFICIENT_CONTEXT_RESULTS.json) · [Timing](S2_CONTEXT_TIMING.json)

## Recorded visualizations

Six CPU-rendered schematic videos replay the first fixed development seed for all three skills and both goals. They show MuJoCo state in world XY with heights, not camera footage. Each replay matches the original physical result and all sampled values. All six videos decode and match their hashes. This seed is illustrative and contributes no additional independent samples.

[Video audit](PRIVILEGED_VIDEO_AUDIT.json) · [Pick goal 0](figures/privileged_state_replay_001/pick_v0.mp4) · [Pick goal 1](figures/privileged_state_replay_001/pick_v1.mp4) · [Drawer goal 0](figures/privileged_state_replay_001/drawer_v0.mp4) · [Drawer goal 1](figures/privileged_state_replay_001/drawer_v1.mp4) · [Push goal 0](figures/privileged_state_replay_001/push_v0.mp4) · [Push goal 1](figures/privileged_state_replay_001/push_v1.mp4)

## Timing and limitations

The two S2 runs recorded about 509.4 and 258.9 seconds of model generation, plus about 5.65 and 5.55 seconds of loading. Tool dispatch is recorded separately and is local. These values exclude other orchestration and do not measure online robot latency. OpenVLA first-action latency and episode duration remain unmeasured.

The first paired protocol and its source hashes were written before capture and execution. Its Git commit was made while the runs were in progress. The follow-up and video protocols were committed before their respective runs. No output was repaired or excluded.

No native OpenVLA closed-loop episode has run. The official 7B checkpoint remains outside the current storage allowance. These studies cannot establish B0/B1 reliability, F execution, G minus T or C manipulation success, or cross-skill learned generalization.
