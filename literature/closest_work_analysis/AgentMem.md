# AgentMem — explicit agent memory steering a separate action model

**Source:** Hu et al., *AgentMem: Agent-Side Memory with Steerable Action Models in Long-Horizon Manipulation*, arXiv:2609.11308v3 (2026-11-30).

AgentMem's multimodal agent maintains selected visual keyframes, issued subgoals and compact facts. It communicates its decision using subgoal language and optional image-space targets. A separate action model receives current RGB and robot state, not episode history. The paper deliberately separates memory contents from command interfaces and reports complementary benefit from semantic records and historical visual evidence.

This is a close conceptual precedent for an agent-memory/action-model system. ACAA's possible distinction is the input interface: contextualized hidden representations from a genuine robot-use model after tool execution, compared with AgentMem-like explicit commands and other matched alternatives. ACAA must include explicit text and target-point baselines; latent conditioning cannot be presented as the first agent-to-action bridge.

Source: https://arxiv.org/abs/2609.11308
