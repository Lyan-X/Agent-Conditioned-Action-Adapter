# Native evaluation loop parity diagnostics

Date 2026-12-19

## Scope

The [registered CPU smoke](OFT_NATIVE_LOOP_PARITY_PROTOCOL.json) exercised the pinned upstream OFT model implementation with randomly initialized tiny vision and language components. It used procedural LIBERO-Spatial scenes, ten stabilization steps and sixteen control steps per arm. The two arms used the upstream episode loop and the thin wrapper respectively. The model used CPU bfloat16 and an OpenCV resize surrogate. No pretrained model or official initial-state archive was loaded.

## Results and failure

The [original run](runs/g03_20261219_111912_native_loop_parity_017.jsonl) completed ten task pairs. Nine matched observations, first action blocks, processor audits, executed traces and outcomes. Task 2 failed the initial-observation check and subsequent actions and traces differed. Both arms timed out. This original failure remains recorded in the [failure record](OFT_NATIVE_LOOP_PARITY_001_FAILURE.json).

The [reset diagnosis](OFT_NATIVE_RESET_DIAG_018.json) repeated task 2 nine times across fresh hard, repeated hard and repeated soft resets. Each group was internally consistent and matched the original B0 observation. The original B1 observation was not reproduced.

The [instrumented replay](OFT_NATIVE_INSTRUMENT_019.json) ran B0/B1 and B1/B0. Both pairs matched component hashes, processor records, first blocks and traces within the audit tolerance of 1e-6. Both arms timed out. The cause of the original mismatch remains unknown. The replays do not replace the failed pair.

## Evaluation guard

The [native pair audit](../../scripts/audit_goal03_native_pair.py) requires the complete ten-task, two-state B0/B1 matrix, pinned model and source identities, matching instructions and initial states, matching first processed observations, finite action blocks and traces, and successful dual-view token audits. It reports incomparable inputs separately from action or execution differences. A pass also requires matching action blocks, traces and outcomes within tolerance. Input equality at the first query does not establish equality at every later query.

Run the offline audit on completed native outputs with

~~~text
python -B scripts/audit_goal03_native_pair.py native <b0.jsonl> <b1.jsonl>
~~~

The command exits with status 1 if the evidence does not pass. The archived smoke can be audited with

~~~text
python -B scripts/audit_goal03_native_pair.py cpu-smoke research/goal03_language/runs/g03_20261219_111912_native_loop_parity_017.jsonl
python -B scripts/verify_goal03_native_loop_evidence.py --verify-report
~~~

The smoke command deliberately returns 1 for the archived failure. The verifier checks protocol and source hashes and reproduces the [derived audit](OFT_NATIVE_LOOP_AUDIT_020.json).

## Research boundary

These tests establish limited integration evidence. They do not measure pretrained OpenVLA-OFT performance, official initial-state reproducibility, language-to-action differences or full S2+S1 latency. All required trained S1 episodes remain unrun. The [resource audit](RESOURCE_CHECK_016.json) records the deployment shortfall.
