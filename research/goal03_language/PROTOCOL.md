# Goal 03 — Protocol

## Baselines

B0 uses the official evaluator and official task wording. B1 uses a thin independent loop with the same wording, initial state, checkpoint, visual inputs, action chunk and success predicate. U receives the underspecified final user instruction. F receives a human-checked complete instruction. T deterministically renders legal tool or history fields and records its conditional tool access. G uses the real Fast-RUA tool loop and its unedited language. G+ adds an explicit constraint-preservation prompt. C supplies the full available text and legal tool responses. Save actual token counts, truncation, raw generations, tool arguments and responses, failures, and all timing components. Never repair G or G+ in place.

F is a diagnostic reference and may fail. Compare F with G and with separately labeled minimal repairs and paraphrases. C and T can condition on scripted retrieval, which must be reported. G minus U combines access and processing. Compare G with T and C for the additional value of the agent.

## Standard regression

Use official LIBERO-Spatial task IDs 0–9 and initial-state indices 0 and 1. Run B0 and B1 on identical states, 20 episodes each. Compare first action chunks and first trajectory divergence. Then run G on those 20 states. Use the official 10 stabilization steps, 8-action chunks, camera ordering, preprocessing, normalization and gripper conversion. Small samples are regression evidence and do not establish noninferiority.

## Context-dependent evaluation

Three candidate families are direct order fields, multi-tool composition, and history updates. Each paired layout must have the same initial physical state, observation, final instruction and random stream while the legal context changes the mutually exclusive goal. Check task reachability, true goal exclusivity and lack of ID, prompt-length or seed leakage before locking physical layouts. The symbolic fixtures in benchmark.py do not yet establish simulator feasibility. C7/C8 process constraints require separate measurable control support.

Plan four development layouts per family for feasibility and eight separately locked development-evaluation layouts per family. Evaluate U/F/T/G/G+ on both variants, 8 × 2 × 5 × 3 = 240 episodes. Add C on the same pairs, 48 episodes. The first plan also includes 40 B0/B1 and 20 G episodes, for 348 total. Pilot, retries and diagnostics are separate. Run an information-sufficient matched subset to estimate the interaction between context need and agent use. Lock its size before execution.

The primary endpoint is the fraction of physical layouts on which both opposing goals succeed. Report paired G−U, G−T, G−C and G+−G differences, wins and losses, and layout-clustered intervals. Report per-episode success, family-balanced aggregates, worst family, failure counts, and latency separately. Record all planned but unrun cells. Repeated replay is not an independent layout.

## Cross-skill

The pinned official task inventory identifies grasp/place, drawer articulation, pushing and switching candidates. Verify each skill with F first. Cross at least two context families with at least three supported skills on separately locked layouts, using the same joint checkpoint. Distinguish trained tasks from unseen layouts. No cross-skill conclusion follows from the task names alone.

## Lock and deviations

The official checkpoint, source revisions, proposed sample budget, split rules, primary endpoint and retry policy are recorded here. The first S2 visual pilot was exploratory and used a previously exposed Stage 1 image. It preceded this protocol record and cannot count as an independent test. Physical scene IDs, image hashes and feasibility checks remain to be locked before official context evaluation. No sealed test has been opened. Failures are preserved and changes receive a new run name and rationale.

## Diagnostic deviations and current evidence

A later fixed S2 pilot repeated four already exposed historical images with prompted lookup names and a text-only submission tool. Its review was defined after observing the outputs. The pilot is not a new independent physical evaluation. The original unguided, guided and transport-failure records remain available.

A separate privileged CPU diagnostic generated procedural simulator states without opening official initial-state files. The controller was revised after observed failures. The fixed matrix retained all 16 attempts. One task 6 initial state failed a native region relation, so the reported 6/8 paired count includes an invalid initial pair. The new seeds were not checked against the separate project's exclusion inventory. These runs cannot establish VLA performance or qualify a locked evaluation set. See the CPU protocol files, raw runs and diagnostic summary.

## 2026-12-19 standard language and symbolic candidates

[Standard capture](STANDARD_LANGUAGE_PROTOCOL.json) used only official Spatial task IDs 0–9 and states 0 and 1. [G](STANDARD_S2_PROTOCOL.json) was fixed before generation. [G+](STANDARD_S2_PLUS_PROTOCOL.json) was fixed after G was observed and before G+ generation. The same captured frames and model were used. Both are language-only runs. Manual semantic review is post-hoc. No S1 rollout was executed.

The [C1–C8 candidates](CONTEXT_SUITE_REPORT.md) are development-only symbolic fixtures. The same four layout seeds are shared across families. Physical feasibility, exclusions, split independence, rendered inputs and policy evaluation remain unverified. Formal holdout states stay sealed. The guarded [standard replay](../../src/acaa_goal03/standard_replay.py) checks initial-state and RGB identity and has not run with the real S1 checkpoint.

## 2026-12-19 symbolic S2 diagnostic

[The fixed protocol](CONTEXT_S2_PROTOCOL.json) used one shared development seed, all eight families, both variants and both prompts. Tool results are executed by the local in-memory registry. Manual text review was post-hoc. Exact canonical ordering and dependency-valid ordering are reported separately. No image or formal holdout was provided.

## Physical process probe

The [CPU protocol](PROCESS_CPU_PROTOCOL.json) fixed the initial development seeds, constraints and scoring. The [diagnostic](PROCESS_CPU_DIAG_PROTOCOL.json) repeated observed failures with additional target logging. The [intervention](PROCESS_CPU_V3_PROTOCOL.json) widened the via tolerance and added two development seeds. All 18 attempts remain recorded. No official initial states or learned policies were used.

## CPU context integration follow-up

The [registered smoke test](OFT_CONTEXT_CPU_SMOKE.md) uses a randomly initialized miniature OFT on a procedural scene. It checks two equivalent text paths for eight control steps. It does not change the primary evaluation or open the holdout.

## Procedural reset audit

The [registered audit](RESET_REPRO_AUDIT.md) checks both goal variants and repeated resets for three procedural tasks. It preserves the original evaluation protocol and does not open official initial states.
