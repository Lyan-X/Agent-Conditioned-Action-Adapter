# Related work and novelty boundary

This review is provisional and based on the cited papers and public repositories available on 2026-12-16. Paper-reported results are not reproductions by ACAA.

| Work | Established method | Relationship and distinction |
|---|---|---|
| Liu et al., 2026 | A six-family study varies textual context content, format and training distribution, including context replacement and planner outputs. | Close empirical precedent. ACAA tests post-tool hidden states against explicit routes in a smaller controlled setting. [Paper](https://arxiv.org/abs/2612.23105) · [Code](https://github.com/choiszt/context-for-vla) |
| ActMem, Dong et al., 2026 | History-conditioned subtask inference; final-layer hidden states form latent Memory CoT conditioning a flow-matching action expert. | Closest latent history-to-action precedent. ACAA cannot claim this bridge is new. Potential difference: actual robot-use tool-result turns and a separate policy interface evaluated against matched complete text/structured routes. [Paper](https://arxiv.org/abs/2611.25461) |
| Unified-RUA, Zhan et al., 2026 | One VLM integrates multimodal reasoning, tool use and continuous trajectory chunks using action tokens and prefix reuse. | Closes broad RUA/tool-to-continuous-action space. ACAA studies an external policy sidecar, which requires proof of utility beyond architecture difference. [Paper](https://arxiv.org/abs/2612.16356) |
| RoboLive, Li et al., 2026 | A learned probe reads target points from frozen VLM prefill attention; an agent composes motion blocks and a programmed controller executes them. | Establishes latent grounding for action targets, but not an independently learned general action-chunk policy. [Paper](https://arxiv.org/abs/2612.15093) |
| Emerge-ICL, Chen et al., 2026 | Interaction context records observations, proposed/executed actions and outcomes; an agent reviews and adjusts frozen policy proposals. | Strong history-guided execution precedent; does not train a latent-conditioned action sidecar. [Paper](https://arxiv.org/abs/2612.22199) |
| AgentMem, Hu et al., 2026 | Agent stores visual keyframes/subgoals/facts and steers a separate action model through explicit subgoals and image targets. | Strong agent-memory/separate-policy precedent; explicit rather than hidden-state interface. [Paper](https://arxiv.org/abs/2609.11308) |
| In-Context VLA, Yang et al., 2026 | Tool-acquired evidence becomes structured language consumed by a policy trained on actions. | Mandatory text/structured baseline for an interface study. [Paper](https://arxiv.org/abs/2608.05738) |
| VLA-Adapter, Wang et al., 2025 | Bridge Attention and action queries connect VLM features to a lightweight policy. | Adapter mechanism is prior art; ACAA's candidate input is executed RUA interaction context. [Paper](https://arxiv.org/abs/2509.09372) |
| OpenRUA, Chu et al., 2026 | Coding agents use terminal and native ROS 2 interfaces as zero-shot visuomotor policies. | RUA/harness precedent, but no locally inspectable model hidden-state contract for ACAA. [Paper](https://arxiv.org/abs/2610.02459) |
| Fast-RUA, Guo et al., 2026 | Open post-trained robot-use model, 3D tools and conversation harness. | Candidate backbone/harness, not a novel ACAA component. [Paper](https://arxiv.org/abs/2612.06021), [repository](https://github.com/roboterax/Fast-RUA) |
| Knowledge Insulation, Driess et al., 2025 | Studies how continuous action experts affect transfer of VLM knowledge. | Motivates measuring backbone retention if ACAA tunes model weights. [Paper](https://arxiv.org/abs/2505.23705) |

## Position

The candidate contribution is empirical and conditional: a provenance-audited, executed RUA tool-return representation interface; paired counterfactual manipulation trials; and fair, end-to-end comparisons against text and structured context. If the latent arm is not useful or does not show a distinct tradeoff, the project will report that and narrow or stop the claim.

[Method-level review](closest_work_analysis/README.md) records training, interfaces, evaluation and overlap for the closest works.
