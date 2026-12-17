# ACAA Goal 02 — Formal acceptance

**Decision: PASS.** The project owner formally accepted Stage 2 on 2026-12-18 (Asia/Shanghai).

## Scope

The acceptance covers the mechanism diagnostics, counterfactual interventions, cross-task evaluation, context robustness, oracle comparisons, supplemental multi-seed controls, ablations and public research provenance. The [Stage 2 report](REPORT.zh-CN.md) indexes the G01–G18 evidence. The [English technical report](../../paper/Agent-Conditioned-Action-Adapter_stage2.pdf) and [complete statistics](runs/stage2_closed_loop_summary_001.json) retain the measured results.

## Accepted conclusions

1. Under controlled conditions, agent internal representations contain information that can affect action decisions.
2. Decodability, policy utilization, visual-spatial grounding and correct execution are distinct stages.
3. The tool-return span was stable under the tested perturbations. Simple controls matched it, so a unique benefit from multi-layer features or consistency training remains unestablished.
4. The learned execution chain has substantial cross-layout transfer difficulties.
5. The evidence does not support general superiority of hidden states over natural language or structured interfaces.
6. The current contribution is mechanism diagnosis and controlled evaluation.
7. Some baselines use one training seed. The supplemental three-seed comparison was a post hoc fairness check after holdout exposure and retains that limitation.

## Freeze and handoff

The [v0.8.2-ablation release](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.8.2-ablation) and its [commit](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/commit/a009a6d5c1bf97b101880a61d07bf25a789d4fad) remain frozen. Historical experiments, negative results and releases are preserved. This acceptance records the project owner's decision and does not imply independent external peer review.

The [sanitized handoff](RESIDUAL_HANDOFF_PUBLIC.md) supports the separate ACAA-Residual research branch. Its private operational inventory is retained in the individual research directory. Stage 2 maintenance and independent review remain in scope. No Goal 03, new large-scale experiments, further lightweight-controller tuning, formal submission, arXiv submission or project-wide licensing is authorized by this acceptance.
