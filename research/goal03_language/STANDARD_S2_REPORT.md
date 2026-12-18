# Standard Spatial S2 language audit

## Scope

The pinned LIBERO-Spatial source supplied task IDs 0–9 and initial-state rows 0 and 1. The capture used ten stabilization actions and the rotated 256 × 256 RGB agent view. Only the first two rows were decoded from each official state archive. States 4 and 5 remain sealed. The [capture manifest](figures/standard_capture_001/capture.json) binds each image, task, BDDL and initial state by hash.

The [RGB replay](runs/g03_20261219_standard_rgb_check_001.jsonl) restored all 20 states on the same isolated CPU simulator and matched all 20 stabilized RGB hashes. This checks the capture on that renderer. Different rendering platforms can produce different pixels.

## Paired language results

The [G protocol](STANDARD_S2_PROTOCOL.json) and [G+ protocol](STANDARD_S2_PLUS_PROTOCOL.json) fix the model, frames, greedy decoding, bfloat16, and source hashes. G+ was specified after observing G and before generating G+. Both use a text-only submission tool. G+ adds the constraint-preservation prompt. These runs have no task lookup tools because the standard instruction is already complete.

| Measure | G | G+ |
|---|---:|---:|
| Completed text | 20/20 | 20/20 |
| Faithful without added detail | 15/20 | 15/20 |
| Added plate description | 5/20 | 5/20 |
| Raw tool trace matched | 20/20 | 20/20 |
| Model generation time | 37.010 s | 41.323 s |
| Model load time | 5.670 s | 5.710 s |

The paired review has 15 faithful/faithful and 5 added-detail/added-detail cases. Added colors or rims were checked against the captured view and judged visually plausible. The labels are post-hoc manual judgments. The two states per task share a task description, so these are not 20 independent task samples. Timings exclude transfer, preprocessing overhead outside generation, and the S1 loop.

The [G raw output](runs/g03_20261219_standard_s2_g_001.jsonl), [G+ raw output](runs/g03_20261219_standard_s2_gplus_001.jsonl), [paired summary](STANDARD_S2_PAIRED_RESULTS.json), and [G+ review](STANDARD_S2_PLUS_REVIEW.json) retain the evidence. No OpenVLA action or closed-loop success was measured. The result does not establish a context benefit or a language-interface advantage.
