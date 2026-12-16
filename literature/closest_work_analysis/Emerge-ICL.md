# Emerge-ICL — interaction-context execution review

**Source:** Chen et al., *Emerge-ICL: A Unified Interaction Context for Robot Use Agent System*, arXiv:2612.22199v1, submitted 2026-12-14.

## Method

The interaction context records observations, proposed and executed actions, and execution outcomes. Before execution, the agent reviews a visualized motion proposal and can execute a bounded prefix, make a local correction, or issue a geometric command. Feedback updates the record for later decisions. The agent and policy remain frozen; adaptation is through context.

## Relationship to ACAA

Emerge-ICL strongly overlaps in using actual interaction feedback to guide robot execution. Its agent acts as a reviewer/controller around a frozen policy, while ACAA proposes supervised training of a continuous policy on a representation formed by the agent. This distinction should be stated precisely; “uses history to improve robotics” is not novel.

## Reported evaluation

The abstract reports 69.90 mean progress on ten RoboDojo tasks and 98.3% across 2,000 LIBERO episodes. Treat these as paper-reported, protocol-specific values; no reproduction was performed.

Source: https://arxiv.org/abs/2612.22199
