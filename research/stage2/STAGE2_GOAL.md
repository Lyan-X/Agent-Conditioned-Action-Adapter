# ACAA Goal 02

Diagnosing Context Grounding and Cross-Task Transfer in Agent-Conditioned Action Policies

The user accepted Stage 1 as PASS on 2026-12-17. The acceptance covered public artifacts and logs. It did not include independent simulator reruns or individual rehashing of the seven policy assets. The frozen baseline is [v0.6.1](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.6.1). The [Stage 1 report](../../FINAL_REPORT.md) and all original results remain unchanged.

The research question is how action policies extract relevant, transferable information from agent representations while remaining stable under irrelevant context. The four questions are availability, utilization, visual grounding and transfer. Results may reject the proposed method.

## Scope and gates

G01–G05 audit mappings and execution, diagnose Task 1, probe frozen representations and test privileged information and spatial interventions. G06–G09 test context perturbations, causal interventions, new held-out scenes and controller dependence. G10–G13 audit related work and evaluate a candidate with matched baselines, multiple seeds and ablations. G14–G18 preserve genuine recordings, reproducible artifacts, English and Chinese reports, public provenance and an independent research decision.

Use the original individual server directory, one idle RTX 4090 at a time and the 20 GiB project ceiling. Check occupancy before each GPU job. Preserve all prior runs. No shared configuration changes or termination of other users' processes. Record resource costs. Public releases require content, provenance and license review. Formal submissions and project-wide licensing require user confirmation.
