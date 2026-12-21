# Goal 03 recovery research report

**Recorded 2026-12-21 UTC. Status PARTIAL.** Native OpenVLA integration and the tested language baselines ran in simulation. The exposed development tasks do not establish independent transfer or a hidden-state advantage. No model was trained in this recovery study.

## Question and scope

Can an upstream robot-use agent pass task information to a pretrained action policy more effectively through internal states than through a complete language instruction? This report covers the conventional S2 + S1 system and the language controls. The separate Residual project owns hidden-state training. No VLA-Adapter model or training recipe is used.

S2 is Fast-RUA-4B-SFT at revision 80e4eac50d9a9a63e3c828af3ab6b6ec41c4d101. S1 is the official joint OpenVLA-OFT checkpoint at revision 638918f3d1c2e43a39a8a20772bdb8b91835e4b7. The [checkpoint lock](openvla_model_lock.json) records all 20 files, totaling 15,454,700,101 bytes. OpenVLA-OFT, Transformers and LIBERO source commits are pinned in [the bridge](../../src/acaa_goal03/openvla_bridge.py). The original checkpoint files were read-only during evaluation.

## Native capability and integration

B0 used the upstream evaluator and B1 the ACAA thin loop. On LIBERO-Spatial, ten tasks and two official initial states per task, both achieved 19/20. All 20 paired traces matched at absolute tolerance 1e-6. Both timed out on task 5, state 1. All 556 processor calls per arm matched untruncated tokenization. This validates the tested integration with the pinned checkpoint. It does not establish transfer to new tasks. [Native regression report](OFT_NATIVE_REGRESSION_REPORT_001.md)

The [integration handoff](OFT_INTEGRATION_HANDOFF.md) describes the policy inputs, action conversion and candidate interfaces. The measured runtime interface is in [OFT_RUNTIME_INTERFACE_001.json](OFT_RUNTIME_INTERFACE_001.json). In one audited observation, the fused two-camera input was [1,12,224,224], vision features [1,512,2176] projected to [1,512,4096], proprioception [1,8] projected to [1,4096], and language-model inputs [1,601,4096]. The action queries [1,56,4096] produced [1,8,7] through the action head. Token length depends on the prompt. The backbone, action head and proprio projector have 7,541,237,184, 151,117,831 and 16,818,176 parameters respectively. The audit used evaluation mode and zero optimizer steps. Proposed injection points remain hypotheses for the separate Residual work.

## Standard language handoff

The same 20 official scene-states were passed through a constraint-preserving Fast-RUA prompt. S2 completed 20/20 text submissions. Four outputs added a destination descriptor whose visual correctness was not independently checked. No lookup tool is required by these standard tasks. The official instruction already specifies the goal.

| S1 input | Success | Notes |
|---|---:|---|
| Official language, B0/B1 | 19/20 each | Matched native regression |
| Raw G+ language | 1/20 | 1,096 tokenizer calls, no mismatches |
| Syntax-normalized G+ | 19/20 | 556 tokenizer calls, no mismatches |

The [raw analysis](STANDARD_001_ANALYSIS.json) and [normalized analysis](STANDARD_001_NORMALIZED_ANALYSIS.json) use the same generated outputs and matched captured observations. The post-hoc [normalizer](../../src/acaa_goal03/standard_language_normalization.py) preserves generated object and destination descriptions and only rewrites supported grammar. It receives no reference instruction. Unsupported text is left unchanged. Task 5, state 1 timed out in the normalized and native runs. Raw text changes several properties at once, so the precise cause of the difference remains unresolved.

## Context-dependent development experiment

Four exposed Spatial layouts, tasks 3, 5, 6 and 7 at state 0, each supply two alternative goals under the same initial observation. C1 uses an order, C3 composes tool lookups, and C5 uses a corrected conversation. Each arm has 24 episodes and 12 paired goal choices. The four layouts are the shared clusters. The registration excludes specified evaluation IDs, but full cross-project physical-state exclusion remains unverified. The registered held-out states were not opened by this development experiment.

| Arm | Input | Success | Both goals in a pair |
|---|---|---:|---:|
| U | Current instruction only | 0/24 | 0/12 |
| F / B2 | Correct complete text in Move grammar | 0/24 | 0/12 |
| T / B3 | Deterministic tool and history rendering | 0/24 | 0/12 |
| C / B4 | Full context as text and tool JSON | 0/24 | 0/12 |
| G / B5 | Actual guided Fast-RUA language | 0/24 | 0/12 |
| G+ / B6 | Actual constraint-preserving Fast-RUA language | 0/24 | 0/12 |
| GC | G+ with an optional preferred-grammar prompt | 5/24 | 1/12 |
| GCN | Post-hoc syntax normalization of GC | 11/24 | 2/12 |
| GN | Post-hoc syntax normalization of G | 12/24 | 2/12 |
| GN+ | Post-hoc syntax normalization of G+ | 13/24 | 2/12 |

F and T produced identical text and matched numeric traces in 24/24 pairs. An eight-episode official-style wording pilot succeeded 5/8, including 4/4 original targets and 1/4 alternate targets. This exposed a target-selection problem as well as sensitivity to prompt form. The [development analysis](DEVELOPMENT_001_ANALYSIS.json), [wording diagnostic](DEVELOPMENT_001_DIAGNOSTICS.md) and [GC analysis](CANONICAL_001_ANALYSIS.json) preserve the separate conditions. The [trajectory figure](figures/development_language_handoff.svg) plots recorded simulator end-effector coordinates. It uses numerical telemetry from the simulator.

G produced complete target and destination text in 18/24 and dependency-linked tool traces in 20/24. It made 40 valid required calls out of 42 attempts. G+ produced 20/24 complete texts, 20/24 linked traces and 32/36 valid calls. GC produced 20/24 complete texts, 24/24 linked traces and 32/32 valid calls. The prompts guide tool selection and provide a submission tool. These results cannot establish autonomous tool discovery. The literal screen is post-hoc and can miss semantic errors. Wrong targets, omitted fields, invalid calls and turn limits remain in the denominators.

The GC prompt was designed after the first results. It requests the checkpoint's preferred simple pick-and-place grammar where appropriate and explicitly allows additional sentences for all constraints. The post-hoc normalizer is a separate control, also developed using exposed results. Neither improvement should be treated as a preregistered result. GC gained five successes over G+ with no losses across the 24 matched episodes. A layout bootstrap gives a descriptive 95% interval of 0.167 to 0.292 for the difference. The same normalizer applied to GC changed 10/24 texts and gained six successes with no losses. Its descriptive layout interval for the difference was 0.167 to 0.333. GCN had seven wrong-goal failures and six timeouts. The [normalized GC analysis](CANONICAL_001_NORMALIZED_ANALYSIS.json) uses the original GC generations. Four clusters are too few for a stable generalization estimate.

GN+ had 8 wrong-goal failures and 3 timeouts. GN had 7 wrong-goal failures, 3 timeouts and 2 missing upstream texts. Lift and contact metrics are simulator proxies. Lift is recomputed against the stabilized position, with a grasp proxy and a 3 cm height increase. The raw online lift summary is retained. Success uses the exclusive task predicates and counts a wrong goal as failure.

## Cross-skill evidence

The native Goal-suite drawer and push tests each completed 2/2 official states. A separate one-layout drawer pilot used two goals with identical observations. Correct explicit language succeeded 2/2, while supplied C1, C3 and C5 context each failed 0/2. [Drawer pilot](DRAWER_CONTEXT_001_ANALYSIS.json) and [skill evidence](runs/openvla_goal_skills_001_B1.manifest.json) give the scope.

The [drawer agent experiment](DRAWER_AGENT_001_ANALYSIS.json) used six prompted Fast-RUA generations on the same drawer layout, with two goals across C1, C3 and C5. The language screen marked 6/6 complete. Four traces were dependency-linked, with 8/10 valid tool calls. All six raw replays timed out. A post-hoc [case and punctuation control](DRAWER_AGENT_001_NORMALIZED_ANALYSIS.json) preserved the words and succeeded 6/6, or 3/3 paired goal choices. It reused the same observation and generations, so this is a format diagnostic. The first capture attempt failed at a simulator wrapper call. A fresh attempt fixed the call and preserved the failed attempt.

The [push experiment](PUSH_AGENT_001_ANALYSIS.json) used the official Goal task 5, state 0, with plate and black-bowl target variants. The explicit-language control succeeded 1/2. The plate succeeded and the bowl timed out. Raw generated language succeeded 0/6 across C1, C3 and C5. The post-hoc format control succeeded 1/6. No paired goal choice succeeded. The literal target and destination appeared in 4/6 generations, while only 1/6 explicitly contained the requested action, target and destination. Four tool traces met the dependency check. The alternative bowl goal remains unverified for reliable execution. The first capture failed at the simulator wrapper and the retry used a new run directory.

These experiments apply the same context families to pick-and-place, drawer opening and pushing. Each additional skill uses one exposed layout. They establish diagnostic coverage and leave multi-layout cross-skill transfer unresolved.

The [selected simulator video](videos/demo_drawer_001.mp4) shows a successful normalized C5 drawer replay. Its [provenance](DEMO_VIDEO_001.json) records 59 camera frames at 10 fps and the source text. The clip was selected after development and is excluded from the study statistics. The footage depicts the simulated robot.

## Matched System 2 and physical feasibility diagnostics

A separate procedural development study used three skills, four shared seeds,
three context families (orders, composed tools, corrected history) and two
alternative goals. Each arm has 72 generations and 36 paired goal comparisons.
The 12 skill?seed scene pairs share four seed blocks. The privileged physical
controllers succeeded on 6/8 pick-and-place, 8/8 drawer and 4/8 push attempts,
with 3/4, 4/4 and 2/4 pairs successful respectively. These controllers read
simulator state and provide feasibility evidence only.

The official observation audit found that the S2 primary image required a
horizontal flip to match the official OpenVLA primary view in all 24 variants.
The paired dual-view/proprioception replay matched in 12/12 pairs. A matched
Fast-RUA follow-up used the aligned primary views. Text labels were assigned
after generation using the recorded P/A/F rubric. A clean tool trace requires
correct calls and arguments, correct results, no errors and accepted submission.
The scaffold guides tool use.

| S2 arm | Complete text, original ? aligned | Clean trace | Complete and clean | Both goals complete |
|---|---:|---:|---:|---:|
| G | 51/72 ? 54/72 | 38/72 ? 44/72 | 26/72 ? 35/72 | 21/36 ? 22/36 |
| G+ | 51/72 ? 56/72 | 44/72 ? 44/72 | 31/72 ? 36/72 | 19/36 ? 24/36 |

This comparison measures S2 text and tool behavior. No S1 rollout was run
on these 72 cases per arm. Repeated templates and four shared seed blocks limit
the descriptive bootstrap estimates. The CPU processor audit covered 432 inputs
with no text truncation, and F/T token IDs matched in 72/72 cases. These checks
do not establish robot success.

[Physical and original S2 study](PAIRED_CONTEXT_REPORT.md) ?
[Aligned S2 results](PAIRED_ALIGNED_S2_RESULTS_001.json) ?
[Semantic reviews](PAIRED_ALIGNED_S2_SEMANTICS_001.json) ?
[Descriptive uncertainty](PAIRED_ALIGNED_UNCERTAINTY_001.json) ?
[Processor audit](PAIRED_ALIGNED_PROCESSOR_AUDIT_001.json)

## Latency and resource observations

One actual sequential G+ C1 episode succeeded. Cold first action took 76.43 s and the cold pipeline 81.90 s. S2 loading took 6.03 s, S2 generation 5.27 s, and S1 reset to first action 2.71 s. The 7.98 s sum is a component estimate with models already loaded, not measured warm end-to-end latency. The cold run includes process handoff, a five-second wait and resource polling. Captured images replace live camera acquisition. [Sequential timing](SERIAL_TIMING_001_ANALYSIS.json)

A prior six-case timing attempt with CPU offload produced six parse errors. It yielded no successful first-action latency. The difference between configurations does not isolate the cause. Episode medians exclude S2 and model loading. Standard raw and normalized S1 episode medians were 12.03 s and 6.67 s respectively, including simulation and instrumentation.

The authorized combined project ceiling is 50 GiB and the shared filesystem reserve is 50 GiB. A single verified idle RTX 4090 was used at a time. The [postflight](RESOURCE_GOAL03_POSTFLIGHT_006.json) records the aggregate checks. The operating-system quota command was unavailable, so enforcement by a separate personal quota remains unverified. No training or optimizer steps were performed. Actual GPU active time was not instrumented. [Allocation windows](RUN_ALLOCATION_004.json) provide wall-clock upper bounds for the completed measured phases.

## Reproduction and evidence

Use the pinned source and model lock, the isolated inference environment and fresh output names. Verify the personal root, live storage and physical GPU/EGL mapping before any execution. The [guarded standard entry](../../src/acaa_goal03/standard_run.py) supports capture-based S2 generation and S1 replay. The [development protocol](DEVELOPMENT_CONTEXT_PROTOCOL.md) and [capture manifest](DEVELOPMENT_001_MANIFEST.json) define the exposed cases. Raw server logs and model weights are not distributed. Each published stream includes its source, public JSONL and gzip hashes.

From the repository root, set the Python path to src and run the following read-only analyses with new output paths.

~~~text
python -B -m acaa_goal03.context_analysis --output <new-development-analysis.json>
python -B -m acaa_goal03.canonical_evidence research/goal03_language <new-canonical-analysis.json>
python -B -m acaa_goal03.canonical_normalized_evidence research/goal03_language <new-normalized-canonical-analysis.json>
python -B -m acaa_goal03.standard_evidence research/goal03_language <new-standard-analysis.json> --normalized
python -B -m acaa_goal03.drawer_agent_evidence research/goal03_language <new-drawer-analysis.json>
python -B -m acaa_goal03.drawer_agent_evidence research/goal03_language <new-normalized-drawer-analysis.json> --normalized
python -B -m acaa_goal03.push_agent_evidence research/goal03_language <new-push-analysis.json>
python -B -m unittest discover -s tests
~~~

[The reproduction guide](GOAL03_RECOVERY_REPRODUCTION.md) records the execution boundaries and commands. For execution, use the guarded entry points in [the source package](../../src/acaa_goal03) with explicit authorization and fresh project-owned paths. The standard runner accepts s2 or replay, and replay accepts the optional --normalize control. The drawer runner accepts capture, s2 and replay. Each run requires the project and peer roots, reserved bytes, GPU/EGL indices and --execute. See the CLI help and source for the remaining model and pinned-source arguments. Runs are sequential on one GPU.

## Decisions and remaining work

The strong language baseline is sensitive to the policy's instruction format. A simple formatting control can recover many standard successes and some development successes. Correct language alone does not solve alternate-target grounding. The results do not show that hidden states outperform language, or that the agent's free-form reasoning transfers to action.

The next scientific work is to establish complete cross-project exclusion provenance before opening an independent test, validate more physically feasible context pairs across skills, and compare equal-information language and hidden interfaces under the separate Agent's protocol. Pre-register any final prompt and analysis before testing. Stronger upstream agents, π0.5, full cross-skill matrices, and live-camera latency remain untested here. The project stays independent of VLA-Adapter. No formal submission, new release or project-wide license is claimed.
