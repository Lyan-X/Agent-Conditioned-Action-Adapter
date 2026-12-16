# Method-level comparison

The review uses the linked papers and the publicly visible repository documentation checked on 2026-12-16. The reported results belong to those authors. ACAA has not reproduced their training or benchmarks. Citations are in [references.bib](../../paper/references.bib).

## ActMem

[Paper v1](https://arxiv.org/html/2611.25461) · [Inference code](https://github.com/LigphiDonk/ActMem)

ActMem serializes timestamped visual history with the current view and instruction. A VLM predicts a subtask. The final-layer states on the generated subtask positions, including their embedding and positional information, condition a flow-matching action expert. Separate gated attention brings current visual features into intermediate expert layers. The paper also describes verification and prefix reuse for consecutive decisions.

The training objective combines subtask token cross-entropy with a conditional flow-matching loss. The authors jointly optimize the backbone and expert. Their ablations remove history, restrict its duration, replace latent subtask states with text embeddings or full tokens, and remove perception attention. Their reported simulation and real-robot evaluations are evidence for that system.

This is direct prior art for history-conditioned latent action generation and for comparing text with latents. ACAA uses a frozen tool-using agent, states at actual tool-return positions, a separate waypoint policy and paired tool interventions. The distinction is narrow and does not establish a new latent-action principle. The public repository describes inference and simulation evaluation. Its README says training and real-robot deployment code are excluded.

## Unified-RUA

[Paper v1](https://arxiv.org/html/2612.16356)

Unified-RUA keeps a language-model head frozen and reserves a masked action vocabulary. Parallel queries decode trajectory coefficients which are reconstructed with a nonperiodic basis. Text and tool output use a complementary vocabulary mask. A cached prefix supports later tool reasoning and trajectory generation.

The reported offline post-training includes trajectory supervision and a training-only anti-shortcut term. The authors compare manipulation, latency and retained tool and visual-language capabilities, and ablate decoding interfaces and trajectory bases. ACAA retains a separate policy and compares the handoff after a real controlled tool return. Unified-RUA already demonstrates a closely related tool-to-trajectory path inside one model. No claim of the first such path is warranted. An official implementation was not verified in this review.

## Planner-to-VLA context study

[Paper v1](https://arxiv.org/pdf/2612.23105) · [Code and results](https://github.com/choiszt/context-for-vla)

Liu and colleagues append context text to the task instruction at action-chunk boundaries. They vary content across perception, knowledge, memory and prediction, and vary precision, length and format. Six VLA families are compared on LIBERO, RoboMME and RoboCasa365, with an additional hidden-history evaluation on LIBERO-Mem.

For each condition, the study post-trains a policy using action supervision. Rule-based context is generated from demonstration state. The authors probe action labels from text and policy features, and remove or replace context during evaluation. A separate experiment trains on outputs from deployed 9B and 27B planners. Its main full-context comparison is limited to seven RoboMME tasks. The paper also reports weaker or uncertain gains in other settings.

This is a close precedent for matched context studies and counterfactual interventions. ACAA measures a different interface contrast between post-tool agent states and explicit representations, using a single frozen agent and a small separate policy. It does not cover the study's breadth. The public repository contains selected research scripts and results. Its README notes that some launch helpers are omitted.

## AgentMem

[Paper v3](https://arxiv.org/html/2609.11308v3) · [Project and code links](https://agent-mem-action-model.github.io/)

AgentMem maintains selected keyframes, issued subgoals and facts on the agent side. The agent emits the current subgoal and optional image-space steering targets. A separately trained action model receives those commands with current observations and robot state. Historical records are retained by the agent's external memory loop.

The agent learns serialized memory updates and commands from causal demonstration prefixes. The action model is fine-tuned with a flow-matching objective. The authors evaluate multiple memory benchmarks and ablate memory and steering interfaces. ACAA shares the separate-policy design. Its comparison uses post-return hidden states and matched explicit interfaces, with a smaller controlled benchmark. It does not establish the benefits of AgentMem's recurrent memory mechanism.

## In-Context VLA

[Paper](https://arxiv.org/html/2608.05738)

VLA-Talker obtains spatial evidence using a perception-tool cascade. It renders evidence into context at keyframes and trains the policy on action tokens while keeping the context read-only. The paper compares generated reasoning, evidence injection and action-only supervision under matched evidence. Its evaluations include LIBERO, SimplerEnv, RoboCasa-GR1 and real-robot tasks.

This makes explicit grounded context a strong alternative. ACAA's scratch text encoder is much smaller and has different pretraining from its latent backbone, so the comparison cannot establish superiority over VLA-Talker. The generated-subgoal arm tests one particular text route.

## VLA-Adapter

[Paper v2](https://arxiv.org/html/2509.09372) · [Code](https://github.com/OpenHelix-Team/VLA-Adapter)

VLA-Adapter connects vision-language features to a lightweight action policy using action queries, cross-attention, self-attention and a learned gate. It studies feature selection and reports simulation and real-robot results. ACAA uses an independently implemented attention adapter and a waypoint head. Cross-attention, action queries and frozen-feature bridging are established ideas. The study concerns the provenance and utility of the post-tool context supplied to that adapter.
