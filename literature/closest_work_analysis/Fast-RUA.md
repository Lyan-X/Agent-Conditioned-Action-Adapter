# Fast-RUA — candidate robot-use model and runtime boundary

**Source:** Guo et al., *Fast-RUA: Post-Training a Real-Time Robot-Use Agent*, arXiv:2612.06021v3 (2026-12-09); source repository pinned locally at `ff50c03655fc18ed111396f810a199d93b56a0b9`.

Fast-RUA trains Qwen models with concise tool-use traces and simulation RL. Its source contains a real conversation/tool loop and robot-use tools. The repository advertises open checkpoints and an inference target of one RTX 4090/5090; the paper reports sub-second tool calls. These are author claims, not results obtained in ACAA.

The inspected model metadata for the 4B SFT checkpoint identifies Qwen3.5-4B, revision `80e4eac50d9a9a63e3c828af3ab6b6ec41c4d101`, Apache-2.0 metadata and a 10,350,019,328-byte safetensors file. The weights have not been downloaded. The pinned source's inspected runtime is primarily OpenAI/vLLM API-oriented; static scanning of the selected runtime paths did not find an `output_hidden_states` path. Therefore using that checkpoint through Transformers and a project-owned dispatcher would be a compatibility harness, not an unmodified official Fast-RUA runtime.

## Required gate

Load exact weights and processor in an isolated environment, construct a real multimodal request, let the model emit a tool call, dispatch it to a registered function, append the actual result to the conversation, reprocess the result with the model, and capture token/message spans and hidden states. Preserve the original tool/language response path when an untrained sidecar is attached. If the tool result is not part of the measured forward pass, do not call the representation tool-conditioned.

Sources: https://arxiv.org/abs/2612.06021 and https://github.com/roboterax/Fast-RUA
