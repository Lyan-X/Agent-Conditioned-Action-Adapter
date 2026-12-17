# Novelty audit

The [related-work review](RELATED_WORK_UPDATE.md) shows substantial overlap in latent memory conditioning, spatial steering, context probes and counterfactual VLA guidance. A new attention layer or invariance loss alone would provide weak differentiation.

A candidate contribution is a controlled decomposition of agent-context availability, spatial grounding and execution with matched nuisance interventions, followed by a minimal method that addresses the diagnosed failure. Its novelty and effectiveness remain open. Compare against explicit text and structured interfaces with the same spatial supervision and controller. Retire the candidate if the simpler controls explain any gain.

## 2026-12-17 · Updated novelty assessment

ProGAL-VLA already aligns symbolic goals to 3D entities. In-Context VLA uses tool-grounded structured evidence. Evidence-Gated Regularization and Saliency-Guided Counterfactual Recomposition directly address nuisance sensitivity. Their results make broad claims about grounding, context selection or invariance inappropriate here. The candidate must be judged against matched pretrained text and structured controls. A useful diagnostic benchmark may remain even if the candidate adds no advantage.

## 2026-12-17 · Further prior art

[Latent Reasoning VLA](https://proceedings.mlr.press/v306/bai26h.html) learns latent reasoning for action generation, and [TacitVLA](https://arxiv.org/abs/2610.17540) studies reasoning supervision and inference-time attention. [IMPACT-VLA](https://arxiv.org/abs/2609.15005) explicitly attributes phase-specific closed-loop outcomes to input modalities. [TRM-VLA](https://github.com/Serenos/TRM-VLA) combines temporal reasoning and memory with action prediction.

These studies rule out broad claims of novelty for latent reasoning, efficient reasoning or counterfactual robot-policy attribution. The present evidence supports a controlled diagnosis and a limited tool-span readout result. It does not establish a generally superior policy or a novel broadly transferable method.
