# Agent-Conditioned Action Adapter

**Concept v0.1 | Proposal recorded 2026-12-16 | Lyan-X**

[Overview](../README.md) · [Paired evaluation protocol](EXPERIMENT_PROTOCOL.md)

## From RUA-Adapter to ACAA

The working idea began as a faster action head for robot-use agents. That framing assumed the agent already exposed a replaceable motion network. An agent may instead generate programs, invoke tools or maintain state outside its model. The revised question concerns the information available to a learned controller when the agent hands off a task.

## Proposed computation

Let C denote the context actually processed by the agent model, including a tool return or prior interaction. External records become available to the adapter only after the agent has incorporated them. Let o and s denote the latest robot images and proprioception.

- Z = F(C) collects selected hidden states from a frozen multimodal model.
- U = P(Z) projects those states into a condition for the action policy.
- A = π(o, s, U) predicts a sequence of continuous robot commands.

The first implementation will tap the model **after it processes the tool return and before it generates a textual subgoal**. Record the input token spans, layer indices and observation time for each sample. Compare a final-layer projection with cross-attention. Multi-layer Bridge Attention is a subsequent ablation motivated by [VLA-Adapter](https://github.com/OpenHelix-Team/VLA-Adapter).

Train the adapter and action policy by imitation on aligned expert demonstrations. Mask targets beyond the episode boundary. The initial LIBERO design uses eight steps of seven control values each. Keep the original language path available and test fixed-input outputs and tool behavior after training.

## What would change our conclusion?

If changing the tool return fails to change target selection, test whether the agent encoded the evidence before attributing failure to the policy. If a structured field matches the latent interface at lower cost, report that result. An improvement over the no-context control alone establishes no advantage over explicit communication.

The study tests the interface under matched evidence. It makes no claim to have introduced latent action conditioning. Access to hidden states, expert demonstrations and a working tool loop are implementation requirements. The agent backbone and the adapter architecture remain open choices.
