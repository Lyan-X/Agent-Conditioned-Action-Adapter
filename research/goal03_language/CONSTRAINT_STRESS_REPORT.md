# Novel symbolic constraint stress test

The [locked protocol](CONSTRAINT_STRESS_PROTOCOL_001.json) uses 16 development-only symbolic cases with new numeric bounds and target/destination combinations. Four shared template seeds each have two variants in C7 and C8. The scene templates are reused. No official held-out scene was opened.

Each case ran the pinned Fast-RUA-4B-SFT with G++ tool guidance, followed by one language review using the same prompt as the previous review study. All 16 original tool traces were canonical. All 16 reviews completed or submitted text. The [raw run](runs/g03_20261219_141123_constraint_stress_001.jsonl) preserves every attempt, and the [paired analysis](CONSTRAINT_STRESS_RESULTS_001.json) retains each case.

| Family | Original joint lexical | Reviewed joint lexical | Original numeric order | Reviewed numeric order | Reviewed explicit XY labels |
|---|---:|---:|---:|---:|---:|
| C7 height | 8/8 | 8/8 | 8/8 | 8/8 | N/A |
| C8 route | 0/8 | 7/8 | 0/8 | 8/8 | 0/8 |

For C8, one reviewed output omitted the meter unit. All reviewed rectangles listed the numeric values in the tool's order and none explicitly labeled the X and Y coordinates. Numeric order does not establish unambiguous axis assignment. The joint lexical screen also requires the original tool trace to be correct.

The original generation took 51.17 model seconds and the additional review 31.81 seconds. Model loading took 5.65 seconds. Original input/output token totals were 18,547/1,166 and review totals were 9,385/756. Peak memory and online robot latency were not measured. The [postflight](CONSTRAINT_STRESS_POSTFLIGHT_001.json) records the selected GPU and filesystem state after the job exited.

The C7 original result differs from the earlier fixed-template experiment. The prompt wording, target/destination combinations and numeric values changed together, so this comparison cannot identify which change caused the difference. These cases do not establish physical generalization, downstream success or any hidden-state advantage.

Run python -B scripts/run_goal03_constraint_stress.py --check-only to verify the locked cases. Use --analyze <run.jsonl> --analysis-output <new.json> to recompute the paired summary. Execution requires the authorized server, existing checkpoint and one verified idle GPU. The [full regression](FULL_REGRESSION_023.json) ran 249 tests with one skip and no failures or errors.
