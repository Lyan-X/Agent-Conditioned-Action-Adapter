# ACAA research timeline

## 2026-12-16 · Concept v0.1

The initial proposal and public summary were recorded on December 16. GitHub reports the [first public repository commit](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/commit/b74ff1cc186e3221397c32abd099b2325c77ca93) at 05:47:29 UTC (13:47:29 in Shanghai).

- [Concept](CONCEPT_V0.1.md) documents the shift from accelerating motion decoding to testing the handoff after a tool result.
- [Protocol](EXPERIMENT_PROTOCOL.md) defines matched trials and the comparison with text and structured fields.
- Next milestone — capture a tool return and its corresponding hidden states in a working agent, then test a counterfactual swap.

This entry documents a proposal. No ACAA training or closed-loop measurements are reported. Future entries should link the corresponding code revision, protocol, run identifiers and outcomes, including unsuccessful attempts.


## 2026-12-16 · Public release and compatibility

- The [v0.1-concept release](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.1-concept) was published at 05:50:28 UTC. Its tag and the first public commit remain unchanged.
- G1_20261216_008 passed a prompted native Fast-RUA tool call and post-return hidden-state extraction. [Run report](runs/G1_20261216_008.json). The public commit introducing this entry contains the corresponding code.
- Scripted grasp diagnostics are ongoing. No learned manipulation result is claimed.
