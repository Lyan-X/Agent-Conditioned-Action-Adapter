# In-Context VLA — grounded language as a policy input

**Source:** Yang et al., *In-Context VLA: Endowing Vision-Language-Action Models with Language via In-Context Post-Training and Agentic Tool Use*, arXiv:2608.05738v1 (2026-08-06).

External detector, depth and VLM tools gather task-relevant evidence. The policy receives structured spatial descriptions and is supervised on actions. The paper argues that grounded language input can be preferable to generating unconstrained CoT inside a low-level control loop.

This work makes structured/tool-derived evidence a required strong baseline for ACAA. For fair comparison, tool calls and returns should be identical across structured-text and latent arms; avoid giving one arm richer evidence or different response timing. Measure complete tool-agent-policy latency separately from the adapter-only path.

Source: https://arxiv.org/abs/2608.05738
