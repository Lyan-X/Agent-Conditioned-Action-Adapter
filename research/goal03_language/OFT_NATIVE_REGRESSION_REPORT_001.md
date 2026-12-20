# OpenVLA native regression 001

## Result

The pinned official joint OpenVLA-OFT checkpoint ran on LIBERO-Spatial with ten tasks and two official initial states per task. B0 used the upstream episode evaluator. B1 used the ACAA thin loop with the same model, preprocessing, action conversion and initial states. Both arms succeeded in 19/20 episodes.

The [paired audit](runs/openvla_native_001_pair_audit.json) found 20/20 comparable pairs and 20/20 parity pairs at an absolute tolerance of 1e-6. It checked initial-state and instruction identity, first-observation hashes, untruncated token audits, first action blocks, executed actions, end-effector positions, termination flags and outcomes. All 556 processor calls in each arm matched the untruncated text tokenization.

## Failure

Both arms failed task 5, state 1, with 230 recorded steps including 10 stabilization steps. The last termination flag was false. The recorded instruction was to pick up the black bowl on the ramekin and place it on the plate. The traces establish the shared timeout, and do not identify the physical cause.

## Evidence and reproduction

- [B0](runs/openvla_native_001_B0.jsonl) and [B1](runs/openvla_native_001_B1.jsonl) contain the full sanitized traces. Their manifests record the original and public SHA-256 hashes.
- [Pilot B0](runs/openvla_pilot_003_B0.jsonl) and [pilot B1](runs/openvla_pilot_003_B1.jsonl) each completed one successful episode with matching traces.
- The [NVIDIA EGL entry](../../src/acaa_goal03/verified_openvla_nvidia.py) and [deployment evidence](OFT_DEPLOYMENT_EVIDENCE_001.md) describe the tested renderer path and earlier failed attempts.
- Run `python -B -m acaa_goal03.native_pair_audit native <B0.jsonl> <B1.jsonl>` with `src` on the Python path. The command exits nonzero if parity fails.

The [exporter](../../src/acaa_goal03/native_evidence.py) preserves numeric traces and removes GPU identifiers, private storage details and raw error text. Original streams remain in the authorized project directory. The manifests let an authorized reviewer verify the source hashes.

## Limits

The 40 executions comprise 20 matched scene-state pairs. They cover standard tasks and one checkpoint. The two runs were sequential and timing includes warm-up effects. Median episode times were 6.487 seconds for B0 and 6.684 seconds for B1. These are episode times and do not measure end-to-end Agent latency. The result validates this integration on the tested inputs. It does not establish contextual language performance, hidden-state benefits or independent cross-task generalization.
