# Paired reset reproducibility audit

Date 2026-12-19

The [registered audit](RESET_REPRO_AUDIT_PROTOCOL.json) used procedural states for LIBERO-Spatial tasks 3, 5 and 6. For each task, two repetitions of both goal variants were instantiated under the current reset procedure and under explicit NumPy seeding before construction and reset. Each restoration used the same procedural state and ten official dummy stabilization steps.

All 24 [recorded restorations](runs/g03_20261219_reset_repro_002.json) completed. In all six task-by-procedure groups, the four restored observations matched byte for byte for both raw camera views and proprioception. Stabilized simulator state and model body positions also matched. Both target goals were initially false in every restoration. [The recomputed summary](RESET_REPRO_AUDIT_RESULTS.json) records hashes and individual groups.

The audit supports the existing reset procedure for these cases. It does not establish repeatability for every task, official initial-state asset, environment version or machine. A prior drawer-specific procedural test did show static-fixture drift, and its failure and recovery remain recorded separately. No model was loaded and no formal holdout was opened. The [first launch](runs/g03_20261219_reset_repro_001_failure.json) failed at import before simulation.

## Reproduction

Use the isolated simulator environment and pinned sources described in [the integration audit](INTEGRATION_AND_SCENE_AUDIT.md). Prepare the candidate BDDL files using the existing registry. Choose fresh D: work and output paths.

~~~text
python -B -m acaa_goal03.reset_repro_audit --upstream .tmp/openvla-oft-upstream --libero .tmp/libero-upstream --candidate-dir .tmp/goal03_candidate_bddl --registry research/goal03_language/candidate_registry.json --protocol research/goal03_language/RESET_REPRO_AUDIT_PROTOCOL.json --work-dir .tmp/<new-reset-run> --output .tmp/<new-reset-run>.json
python -B -m acaa_goal03.reset_repro_report --raw .tmp/<new-reset-run>.json --protocol research/goal03_language/RESET_REPRO_AUDIT_PROTOCOL.json --output .tmp/<new-summary>.json
~~~
