# Context robustness

Test metadata, field order, paraphrase, history length, distractor tools, object descriptions, context position and visual distractors. Preserve the target and verify semantic equivalence. Match token length and positions where possible. Conflicting information forms a separate condition. Report paired success and action consistency with relevant-context sensitivity.
# Context robustness

The Stage 1 audit-marker result motivates a paired benchmark. Hold the target and scene fixed while varying metadata, JSON formatting, paraphrase, irrelevant history, position of unrelated text, an archived tool call and an archived object note. The replay script checks the original tool result and input hash. It dispatches any added archive call and checks the target descriptor. Added history and notes are synthetic distractors. The original model-selected call is reused.

Measure descriptor accuracy, action consistency, correct target response to a changed assignment, and paired closed-loop success. Report perturbation type, token length and truncation. Context changes that alter task meaning require separate evaluation. Visual distractors require a physically validated scene intervention.

The proposed invariant readout uses paired metadata and formatting examples from training scenes. Evaluate unseen perturbations and the independent layouts without tuning on them. Compare with the clean readout and the same visual detector and controller.
