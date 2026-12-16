# Unified-RUA — closest robot-use-agent/continuous-trajectory precedent

**Source:** Zhan et al., *Unified-RUA: Unifying Multimodal Reasoning and Continuous Trajectory Generation in a Robot-Use Agent*, arXiv:2612.16356v1, submitted 2026-12-10.

## Method

Unified-RUA combines multimodal reasoning, tool use and continuous trajectory output inside one VLM. A dedicated action sub-vocabulary decodes trajectory chunks in one forward pass through the frozen language head. Masking separates action tokens from text/tool calls. The model can deliberate and call tools, then reuse its cached prefix to generate a trajectory. This is native action decoding rather than a separate action sidecar.

## Relationship to ACAA

It establishes the broad intersection of RUA context and continuous motion. ACAA's candidate distinction is an explicit, separately trainable policy interface that exposes and audits contextual states, enabling controlled comparisons against text and structured channels. The paper's existence makes the claim “first RUA with continuous actions” untenable and raises the bar for showing why a sidecar is useful.

## Evaluation needed

- Include an end-to-end RUA-native action route when the released model and evaluation contract are available.
- Compare action delay and success at equal sensor and tool evidence.
- Verify tool-return context and action-token leakage controls.
- Treat author-reported results as context, not reproduced baselines.

The arXiv page did not provide a verified code/weight link during this audit; recheck before planning exact reproduction.

Source: https://arxiv.org/abs/2612.16356
