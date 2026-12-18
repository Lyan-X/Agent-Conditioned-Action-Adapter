# Supplied transcript 001 — failed submission

All 32 planned generations completed inference, but none submitted a legal instruction. All emitted a syntactically valid, unregistered `robot` call. The original runner labeled these `parse_error`; the review script distinguishes an unregistered tool from malformed syntax. The calls were never executed.

Sixteen calls requested a pick and named a near/far bowl. The remaining sixteen requested a move, with some underspecified object and destination fields. These are model outputs, not robot actions or successful instructions. No repair was applied to the raw record.

The supplied transcript and single-turn condition differs from the earlier interactive G/G+ scaffold. The result is a failure of this configuration and does not establish that the model cannot express the instruction. Before another run, preregister the same prompt and supplied transcript with the original five-turn budget and consistent errors for unregistered tools. Preserve both runs.
