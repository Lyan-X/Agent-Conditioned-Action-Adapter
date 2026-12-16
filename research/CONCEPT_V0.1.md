# Agent-Conditioned Action Adapter (ACAA) — Concept v0.1

**Status:** proposed research concept; not peer reviewed.
**First recorded proposal:** 2026-12-16 (Asia/Shanghai), earliest date established by the currently available project record.
**Document created:** 2026-12-16 in the local research workspace.
**First public commit:** [b74ff1c](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/commit/b74ff1cc186e3221397c32abd099b2325c77ca93), 2026-12-16 05:47:29 UTC. The [v0.1-concept release](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.1-concept) was published at 05:50:28 UTC.
**Author attribution:** authenticated GitHub account `Lyan-X`. No legal name or institutional affiliation is asserted here.

## 1. Formation and evolution

The project grows out of the earlier RUA-Adapter/VLA-Adapter line of work, which explored lightweight policy modules bridging pretrained vision-language representations to continuous actions. ACAA shifts the conditioning question from static visual-language features toward the contextual state of a robot-use agent across turns: what it has observed, which tools it actually called, what the tools returned, and which interaction outcomes are available before the next action.

The exact historical moment when this concept was first conceived is not recoverable from the currently inspected evidence. This version records the first verifiable ACAA proposal available in the project record. It does not claim that date as the earliest private thought or retrospectively assign dates to earlier work.

## 2. Agent and Policy

An **Agent** is a general-purpose robot-use system. It interprets goals, processes observations and interaction history, decides whether to reason or invoke a tool, dispatches actual calls, receives tool results and may use language or code to continue. Agent context is useful only with provenance: an intended call is not an executed call, and an unreturned output is not a tool result.

A **Policy** is a learned continuous controller mapping current visual/state inputs and permitted context to bounded action chunks. It is evaluated through its action output and the closed-loop controller, not its narrative explanation.

The **Action Adapter** is the learned interface that exposes selected agent representations to the policy, alongside current observations and robot state. The adapter supplements the agent's existing text/tool route; its benefit is a hypothesis to test.

## 3. Core question

> How can learned continuous-action policies directly leverage the reasoning, memory, and tool-interaction context of general-purpose robot-use agents, without requiring these contexts to be re-encoded as explicit textual subgoals?

## 4. Proposed architecture

1. A pinned multimodal RUA receives the task, current images/state and eligible history.
2. The RUA emits a tool call; a registered dispatcher executes the actual function.
3. The actual result and provenance are appended to the conversation and reprocessed.
4. Selected contextual hidden states from that forward pass are extracted with exact token/layer spans.
5. A learned adapter combines these states with current-view features and robot state.
6. A continuous action policy emits a chunk to the benchmark controller.
7. The original RUA language/tool route remains available and is measured for preservation.

## 5. Mathematical formulation

Let \(C_t=(G,M_t,H_t^{obs},H_t^{tool},H_t^{reason})\) be eligible task context, including only observations, executed tool calls/results and reasoning/history permitted by the model interface. Let \(I_t\) be current visual inputs, \(s_t\) robot state, and \(T_\theta\) the pinned processor/template:

\[
X_t=T_\theta(I_t,G,C_t,s_t),\qquad Z_t^\ell=F_\theta^\ell(X_t)\in\mathbb R^{B\times S_t\times d_\theta},\ \ell\in\mathcal L.
\]

For selected current visual features \(V_t\), learn adapter and policy parameters \(\phi,\psi\):

\[
U_t=P_\phi(\{Z_t^\ell,M_t^\ell\}_{\ell\in\mathcal L},V_t,s_t),\qquad
\widehat A_{t:t+H-1}=\pi_\psi(U_t)\in\mathbb R^{H\times d_a}.
\]

The action chunk horizon \(H\), dimensionality \(d_a\), selected states, masks and normalization are not assumed until the chosen benchmark's controller contract is audited. A hidden representation is called tool-conditioned only when the actual result appears in the message/token span of the forward pass that produced it.

## 6. Hypotheses

- **H1 — Context information:** with current pixels, task and state fixed, post-return agent states distinguish paired contexts that imply different actions.
- **H2 — Policy use:** the learned adapter can exploit that distinction on held-out task families and closed-loop trials.
- **H3 — Interface comparison:** with the same evidence, latent conditioning is competitive with complete text and structured evidence; a negative result is acceptable.
- **H4 — Runtime tradeoff:** avoiding a generated subgoal can save time only if end-to-end timings, including tool calls and model forwards, support it.
- **H5 — Preservation:** adding a sidecar can retain the agent's original tool/language path, verified experimentally rather than inferred from unchanged weights alone.

## 7. Existing-method boundary

ACAA is not a first latent-to-action claim. ActMem uses latent memory states from history-conditioned subtask inference to condition a flow action expert. Unified-RUA natively combines multimodal reasoning, tools and continuous trajectories. RoboLive probes frozen VLM internals for continuous target points. Emerge-ICL uses interaction feedback to review and correct frozen policy proposals; AgentMem steers a separate policy using explicit subgoals and targets; In-Context VLA injects grounded structured language. ACAA's candidate difference is a controlled study of an executed external RUA tool-return representation and its separate policy interface under paired counterfactuals. Whether that difference produces a meaningful contribution remains unknown.

## 8. Experimental plan

Build paired trials with identical scene, current images, instruction and proprioception but a single task-relevant interaction-context change that changes the correct action. Compare: current-only, raw/full text, concise agent subgoal, structured fields, latent RUA states, plus a native RUA action route when available. Add shuffled, stale and swapped tool-return controls; split by task family before extracting states; audit labels and prompts for leakage.

Report closed-loop success with confidence intervals, paired action consistency, action errors and failure types, full end-to-end P50/P95 latency, peak GPU memory and checkpoint size. Record actual tool code, arguments, results, processor/model hashes, message spans, action/controller contract and experiment RUN. Validate the real model/tool path before training. Synthetic unit tests do not count as manipulation results.

## 9. Current evidence state

At first publication the proposal and protocol were public. Subsequent work implemented a tensor-level adapter and provenance-aware context records. Eight synthetic tests passed. A prompted Fast-RUA native tool call and post-return hidden-state extraction passed in G1_20261216_008. This gate provides no trained checkpoint or manipulation success evidence. Existing results from the prior VLA-Adapter line remain separate.


## Initial public example

The first public README described two identical table views and the instruction to move the customer’s cup to the tray. A lookup identifies the customer’s cup. The proposed intervention changes the lookup while keeping the current view, instruction and robot state fixed. The later compatibility gate used a different, read-only robot-state query.

The original public version remains available through the v0.1-concept tag. These expanded notes were added after publication.
