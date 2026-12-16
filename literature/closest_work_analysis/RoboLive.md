# RoboLive — latent target grounding precedent

**Source:** Li et al., *RoboLive: Real-Time Robot Manipulation with Vision Language Models through Latent Grounding*, arXiv:2612.15093v1, submitted 2026-12-09.

## Method

RoboLive reads a continuous target point from a frozen VLM's prefill attention maps using a small learned probe. An agent composes compact motion blocks, and a multi-rate harness executes them with a programmed 20 Hz controller. It is a latent grounding interface, not a learned general action-chunk policy.

## Relationship to ACAA

The paper already makes “action-relevant information can be read from a frozen VLM prefill” an established idea. ACAA differs only if it learns continuous action chunks conditioned on a verified RUA's contextual interaction/tool-return states, rather than a target-point probe. This is a difference in representation, output and training objective, not evidence by itself of scientific value.

## Controls

Include decoded point/bounding-box or structured-coordinate baselines where applicable. Report grounding-only and full closed-loop control separately. Do not compare author-reported no-pause LIBERO-PRO claims directly to ACAA LIBERO episodes without matching evaluation protocols.

Source: https://arxiv.org/abs/2612.15093
