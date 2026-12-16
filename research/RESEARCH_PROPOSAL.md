# ACAA Research Proposal

**Status:** this document preserves the original proposal. The [research log](RESEARCH_LOG.md) and [benchmark](BENCHMARK.md) record subsequent experiments.

## Question

Given the same instruction, current image, robot state and task-relevant external evidence, can a learned continuous-action policy consume hidden states formed by a genuine robot-use agent after it processes the real multi-turn/tool context and produce the corresponding action without first asking the agent to emit a textual subgoal?

## Method-level scope

Prior work establishes latent history conditioning (ActMem), latent target grounding (RoboLive), direct continuous motion in RUAs (Unified-RUA), context-guided execution review (Emerge-ICL), explicit agent-side memory steering (AgentMem), tool-grounded language injection (In-Context VLA), and Bridge Attention policy adaptation (VLA-Adapter). ACAA should test the still-unverified intersection: actual outputs from a real queried tool are appended to a real RUA conversation, encoded by its pinned backbone, and directly available to a separate learned action policy, with counterfactual contexts and matched text/structured interfaces.

The agent may still reason, call tools and retain history. No text-interface failure is presumed.

## Initial formulation

Let the external state be \(C_t=(G,M_t,H_t^{obs},H_t^{tool},H_t^{reason})\). Let \(T_\theta\) be the exact pinned chat template/processor:
\[
X_t=T_\theta(I_t,G,C_t,s_t),\qquad
Z_t^\ell=F_\theta^\ell(X_t)\in\mathbb{R}^{B\times S_t\times d_\theta}.
\]
Record exact token IDs, image patches/crops, masks, message spans and selected layers. Tool state is not assumed to exist in hidden states unless the tool return was fed through that forward pass.

A trainable adapter conditions action queries on selected \(Z_t^\ell\), current-view features \(V_t\), and proprioception \(s_t\):
\[
U_t=P_\phi(\{Z_t^\ell,M_t^\ell\}_{\ell\in\mathcal L},V_t,s_t),\qquad
\hat A_{t:t+H-1}=\pi_\psi(U_t).
\]
Use H=8, d_a=7 only after confirming the LIBERO action/controller contract. Frozen backbone is an initial condition, not a design axiom.

## Hypotheses

- H1: after a real tool result is appended and reprocessed, agent representations contain information predictive of a counterfactual target.
- H2: direct hidden-state conditioning controls a learned policy on held-out tool/history pairs.
- H3: under matched available evidence, latent conditioning is competitive with complete text and structured inputs; parity or loss are valid outcomes.
- H4: removing text generation/re-encoding reduces interface time if end-to-end timing, including agent reasoning and tool calls, confirms it.
- H5: an action sidecar can coexist with the original tool/language route. Frozen hashes do not alone prove unchanged behavior.

## Falsification

The claim is unsupported if the latent arm cannot distinguish paired contexts after scene, pixels, state and task are controlled; depends on action labels leaking into inputs; loses to text/structured interfaces without useful latency benefit; or genuine RUA/tool context cannot be captured faithfully.

## 2026-12-16 · Implementation update

The frozen Fast-RUA gate and controlled tool-return capture passed. A shared waypoint controller, paired tool and history tasks, and explicit interface baselines implement the initial proposal. The generated-subgoal comparison is tracked separately from the deterministic rendering. See the [method review](closest_work_analysis/README.md) and [reproduction guide](REPRODUCTION.md).
