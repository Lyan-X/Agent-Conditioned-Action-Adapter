# Procedural Fast-RUA language diagnostic

## Scope

The registered paired capture retained four procedural layouts. Three passed the physical-pair checks. Task 6 failed its native initial relation after stabilization, so the original registered paired S2 experiment did not run. The separate post-capture language diagnostic used all four retained images, including the diagnostic-only image for task 6. It does not establish physical success or VLA capability.

The model was the pinned Fast-RUA-4B-SFT in bfloat16, greedy decoding. Both prompts used guidance for the legal tool names and a text submission tool. G+ additionally requested preservation of constraints and updates. Each family used two target variants per layout. C5 has no tool call. The same image was deliberately used for both textual variants, including the invalid physical pair.

## Results

| Family | G complete text | G+ complete text | G canonical tool trace | G+ canonical tool trace |
|---|---:|---:|---:|---:|
| C1 direct field | 8/8 | 8/8 | 7/8 | 8/8 |
| C3 composed lookup | 8/8 | 8/8 | 8/8 | 8/8 |
| C5 history update | 6/8 | 7/8 | 8/8 | 8/8 |
| All | 22/24 | 23/24 | 23/24 | 24/24 |

All 48 generations completed. Manual text review judged the target, destination and active update against the registered textual reference. One cabinet-source paraphrase was accepted. Both arms selected the stove instead of the cookie-box target in task 6, C5 variant 0. G also selected the cookie-box target instead of the cabinet in task 3, C5 variant 1. In task 5, C1 variant 1, G repeated the same order lookup before submitting correct text. A canonical C5 submission alone gives no evidence of memory use.

Paired complete-text outcomes were 22 both correct, one G+ only and one both incorrect. These 24 pairs share four layouts, so they are not 24 independent physical trials. For the three layouts passing target-relation and pair checks, the text counts were 17/18 and 18/18. These counts are descriptive and do not establish a stable prompt advantage. The deterministic T reference is constructed from the same specified information.

## Cost and provenance

The 48 generations used 113 model calls and 159.22 seconds of measured generation time. Model loading took 5.80 seconds. These exclude hash checks, SSH and other overhead. Peak GPU memory and complete online S2+S1 latency were not measured. One preflighted RTX 4090 was used. The selected device had no compute process and 0% utilization at postflight.

The raw run, per-output review labels, source lock and analysis scripts are retained. The first analyzer output had an incorrectly escaped destination expression and omitted the common "to" wording. It is retained as failed analysis and must not be used for destination counts. The corrected output and manual review are separate files.

## Limitations

The S2 prompt explicitly guided tool choice. The experiment does not establish autonomous tool planning, visual target grounding or downstream execution. Task 6 is a language-only diagnostic because its native physical predicate failed. No trained OpenVLA-OFT S1 episode was run. The original B0/B1 and context rollout matrix remain blocked by storage and quota.
