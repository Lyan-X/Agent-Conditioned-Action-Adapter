# Context robustness

Test metadata, field order, paraphrase, history length, distractor tools, object descriptions, context position and visual distractors. Preserve the target and verify semantic equivalence. Match token length and positions where possible. Conflicting information forms a separate condition. Report paired success and action consistency with relevant-context sensitivity.
# Context robustness

The Stage 1 audit-marker result motivates a paired benchmark. Hold the target and scene fixed while varying metadata, JSON formatting, paraphrase, irrelevant history, position of unrelated text, an archived tool call and an archived object note. The replay script checks the original tool result and input hash. It dispatches any added archive call and checks the target descriptor. Added history and notes are synthetic distractors. The original model-selected call is reused.

Measure descriptor accuracy, action consistency, correct target response to a changed assignment, and paired closed-loop success. Report perturbation type, token length and truncation. Context changes that alter task meaning require separate evaluation. Visual distractors require a physically validated scene intervention.

The proposed invariant readout uses paired metadata and formatting examples from training scenes. Evaluate unseen perturbations and the independent layouts without tuning on them. Compare with the clean readout and the same visual detector and controller.


## 2026-12-17 · Controlled replay results

The seven text perturbations were replayed through frozen Fast-RUA after checking the original input hash. Added archive calls were dispatched; history and object notes are synthetic benchmark content. The offline analysis uses fixed initial RGB and compares first target estimates. Full per-assignment results are in `runs/stage2_context_analysis_t{0,1}_001.json`. These are waypoint or target estimates, and do not measure closed-loop success.

For Task 0 tool contexts, the frozen Stage 1 policy selected the nearest target in 40/40 assignments under every tested variant. Its mean waypoint shift from clean ranged from 0.0097 m for formatting to 0.0179 m for the object note. The grounded clean and invariant readouts each selected 40/40 on clean contexts across all three seeds. An archived object note reduced both to 20/40. Moving unrelated text before the task reduced the invariant readout to 26/40, 25/40 and 25/40 across seeds 7, 19 and 31. The clean readout retained 40/40 in that condition.

On Task 1 tool contexts the grounded clean nearest-target counts were 38/40, 36/40 and 32/40 across seeds. The invariant readout had the same clean counts and 28/40, 28/40 and 26/40 under the position perturbation. Training on metadata and formatting has therefore not established broad invariance. The object-note condition exposes sensitivity to the location of the final token span. Task 1 Stage 1 outputs were only 20/40 nearest target with about 0.30 m mean target error.


## 2026-12-17 · Guarded diagnostic closed loop

The three-seed Task 0 tool paired success was 90.0% for both the clean and consistency readouts under clean context. Under the position perturbation, the consistency readout fell to 26.7%, while the clean readout remained at 90.0%. Both reached 0% paired success with an archived object note. Task 1 paired success remained zero in all tested variants. The training perturbations did not establish broad invariance.

The tested variants are controlled replays of recorded tool turns. The archived note is synthetic and leaves the intended task unchanged. These results reuse the same physical trajectory for an identical binary choice and controller. The number of independent scenes is 20 per diagnostic task, with three training seeds. [Raw records](runs/stage2_diagnostic_guard_records_001.jsonl) and [paired statistics](runs/stage2_diagnostic_guard_summary_001.json) preserve the individual conditions.
