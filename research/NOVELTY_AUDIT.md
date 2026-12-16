# Novelty audit (provisional; checked 2026-12-16)

Status: provisional method-level audit, 2026-12-16. The broad claim that hidden-state or latent-memory conditioning improves continuous robot actions is already established by nearby work. ACAA must be framed as a controlled interface study and may be non-novel if it cannot establish a distinct result.

## Closest work and boundary

| Work | Established | Difference that could remain for ACAA | Risk |
|---|---|---|---|
| ActMem (Dong et al., 2026) | Hidden states from history-conditioned subtask inference are passed as latent Memory CoT to a flow-matching action expert; current perception is separately grounded. | ACAA could study real robot-use agent turns and executed tool returns, rather than a VLA's task-history/subtask memory, with matched text/structured controls and causal context pairs. | Very high: latent context to continuous action policy is not new. |
| Unified-RUA (Zhan et al., 2026) | A single VLM natively combines reasoning, tools, and continuous trajectory chunk decoding; tool deliberation reuses cached prefix. | ACAA uses a separate learned action policy behind an explicit sidecar interface, allowing isolated comparison with text routes. | Very high on RUA context to continuous trajectories; the architectural distinction alone may not be enough. |
| RoboLive (Li et al., 2026) | Frozen VLM prefill attention is probed for continuous target locations; motion blocks are composed by an agent. | ACAA predicts a full learned action chunk from contextual representations, including actual tool/history evidence, rather than decoding a point from attention. | High on reading action-relevant internal features; different output/control contract. |
| Emerge-ICL (Chen et al., 2026) | A unified interaction record of observation, proposed/executed action, and result guides review and correction before execution. Agent and VLA remain frozen. | ACAA trains a policy to consume agent representations instead of using an agent to select/modify a prepared policy action. | High on interaction context for execution; no learned latent action sidecar. |
| AgentMem (Hu et al., 2026) | Agent-managed keyframes, subgoals and facts guide a separate action model through explicit commands/targets. | ACAA tests internal representations from a real RUA turn and tool return versus explicit text/structured interfaces. | High on agent memory guiding a separate policy. |
| In-Context VLA / VLA-Talker (Yang et al., 2026) | Tool evidence is formatted as structured language for a policy trained on action output. | ACAA directly tests hidden-state interface against matched textual and structured evidence. | Strong baseline; likely absorbs much of the practical gain. |
| VLA-Adapter (Wang et al., 2025) | Bridge Attention and action queries connect vision-language features to continuous actions. | ACAA's distinguishing input would be executed RUA interaction context, not merely current VLM features. | Adapter mechanism itself is not new. |

## Research position

The defensible question is whether, with identical observations and externally available evidence, a separately trained policy can use the contextualized representation of a pinned RUA after an actual tool return to predict and execute the right counterfactual action, and what is gained or lost versus complete text and structured interfaces. This is not a first latent-to-action claim. The contribution depends on (1) faithful model/tool provenance, (2) controlled counterfactual pairs where only relevant context changes, (3) matched interface baselines, (4) closed-loop evidence, and (5) a measured resource/latency tradeoff.

## Stop / reframe criteria

1. If the representation does not change or predict actions across context pairs with pixels, state and instruction held fixed, reject H1/H2.
2. If the model's real tool loop cannot be replayed and provenance recorded, do not call the input RUA context.
3. If only artificial text tool returns are available, label them simulated and narrow claims accordingly.
4. If the text/structured controls match or outperform with no measured end-to-end benefit, report that result; do not imply superiority.
5. Do not claim novelty for cross-attention queries, frozen VLM features, latent memory, or an action sidecar alone.

## Source register

- ActMem: https://arxiv.org/abs/2611.25461
- Unified-RUA: https://arxiv.org/abs/2612.16356
- RoboLive: https://arxiv.org/abs/2612.15093
- Emerge-ICL: https://arxiv.org/abs/2612.22199
- AgentMem: https://arxiv.org/abs/2609.11308
- VLA-Talker / In-Context VLA: https://arxiv.org/abs/2608.05738
- VLA-Adapter: https://arxiv.org/abs/2509.09372

## 2026-12-16 · Additional comparison

The [planner-to-VLA study](https://arxiv.org/abs/2612.23105) examines textual content, format, context interventions and training on planner outputs across six policy families. It is a close empirical precedent. The [method review](closest_work_analysis/README.md) records the overlap and limits of this project.
