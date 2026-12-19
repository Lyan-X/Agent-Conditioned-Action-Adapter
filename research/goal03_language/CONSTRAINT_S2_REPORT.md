# Numeric constraint language comparison

Date 2026-12-19

## Question and scope

Can an explicit final check against tool-returned numbers preserve process constraints in a language handoff? The prior symbolic C7 and C8 diagnostic omitted the numeric bounds. The [registered comparison](CONSTRAINT_S2_PROTOCOL_V3.json) tests G+ against G++ on the same four development seeds, two variants and two task families. G++ adds a request to copy endpoints, axis labels and meter units from tool results. No tool answers or goal labels are inserted into the prompt.

This comparison was motivated by the earlier results. The first development seed had already been seen. Seeds share task templates and constraint values, so these are not sixteen independent physical scenes. The experiment used text-only symbolic inputs and the pinned Fast-RUA-4B-SFT in bfloat16 with greedy decoding. It did not run a robot policy or open the formal holdout.

## Observations

| Family | Arm | Completed | Canonical tool chain | Target and destination mentioned | All numeric bounds and units |
|---|---|---:|---:|---:|---:|
| C7 carrying height | G+ | 8/8 | 8/8 | 8/8 | 0/8 |
| C7 carrying height | G++ | 8/8 | 8/8 | 8/8 | 0/8 |
| C8 route exclusion | G+ | 8/8 | 8/8 | 8/8 | 0/8 |
| C8 route exclusion | G++ | 8/8 | 8/8 | 8/8 | 0/8 |

Both arms returned the same height instruction across all C7 cases, referring to the ordered height without its endpoints. C8 instructions named route A or B without its rectangle coordinates. The raw text and tool results are in the [32-generation run](runs/g03_20261219_123056_constraint_s2_003.jsonl). The [paired analysis](CONSTRAINT_S2_RESULTS.json) and [provenance audit](CONSTRAINT_S2_REPRO_AUDIT.json) preserve all case checks. All four overlapping G+ outputs matched the earlier run in text and tool traces.

The numeric screen checks for the presence of required values and a meter unit. It does not validate axis assignment. Manual inspection confirmed that these outputs omitted the values. The deterministic T renderer can carry the numeric fields in text. Its downstream effectiveness and the effect of a learned hidden-state interface remain unmeasured.

## Cost and failure provenance

Measured generation time was 91.08 seconds and loading took 5.73 seconds. Peak GPU memory and online S2+S1 latency were not measured. The selected GPU was idle at postflight. The [resource snapshot](RESOURCE_CHECK_018.json) records the shared project budget and physical disk space.

Two earlier launches failed before generation. The [first failure](CONSTRAINT_S2_RUN_001_FAILURE.json) and [second failure](CONSTRAINT_S2_RUN_002_FAILURE.json) record their raw hashes. The write guard blocked PyTorch's distributed JIT temporary files. The final run compiled the unchanged non-scriptable template in memory, while scripted distributed templates and Python filesystem writes remained blocked. The model, prompts and decoding were unchanged across attempts. The private stderr logs are retained locally.

## Reproduction

Use the pinned existing checkpoint and an authorized idle RTX 4090. The [v3 runner](../../scripts/run_goal03_constraint_s2_v3.py) checks source and fixture hashes, storage, GPU and EGL mapping before loading. Run `python -B scripts/run_goal03_constraint_s2_v3.py --check-only` to verify the bundle locally. The runner requires explicit server, model, project, GPU and EGL arguments for execution. Choose a new run name.

Use `python -B scripts/analyze_goal03_constraint_s2.py <run.jsonl> --output <new-results.json>` for a fresh analysis. Run `python -B scripts/verify_goal03_constraint_evidence.py --verify-report` to check the archived evidence.
