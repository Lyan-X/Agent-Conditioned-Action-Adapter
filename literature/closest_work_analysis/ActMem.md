# ActMem — closest latent-memory-to-action precedent

**Source:** Dong et al., *ActMem: From Latent Memory Reasoning to Grounded Robotic Action*, arXiv:2611.25461v1, submitted 2026-11-19.

## Method

The system reads timestamped interaction video/history plus a current view and instruction. A VLM infers the current subtask. Final-layer hidden states formed while generating the subtask are retained as a latent Memory Chain-of-Thought and condition a flow-matching action expert; the action expert can separately attend to current-view contextual features. The paper also reuses computation across consecutive decisions for long-history efficiency.

## Results and release

The abstract reports 71.1% task success and 80.8% completion success on RoboMemArena, 73.8% average on MIKASA-Robo and 68.8% average on its real-robot memory tasks. These are author-reported numbers, not independently reproduced here. The arXiv page links code/checkpoints; the repository description indicates inference/evaluation release while training/deployment details should be checked before relying on reproducibility.

## Relationship to ACAA

This work rules out novelty claims for using hidden memory reasoning to condition continuous actions. A possible distinction is whether a general RUA's actual tool-return turn and multi-turn interaction can be encoded and consumed by a separately learned policy, studied against matched full-text and structured evidence with causal context swaps. The distinction is meaningful only if the tool execution provenance is real and the paired tests isolate context from pixels, instruction and state.

## Risks and controls

- Same conceptual bridge: history representation → action expert.
- ActMem's task-derived latent memory may already encode the relevant decision; ACAA must not imply its evidence is a different kind of memory without defining the comparison.
- Use the same scenes and labels across latent, full-transcript, summary, structured and current-only controls.
- Report frozen versus trainable backbone as a factor, not an assumed advantage.

Source: https://arxiv.org/abs/2611.25461
