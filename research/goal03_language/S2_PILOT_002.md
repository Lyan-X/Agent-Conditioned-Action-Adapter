# Fast-RUA prompted-tool diagnostic 002

The first guided launch failed before model execution because Windows line endings reached the remote shell. The empty output and failure record are preserved. A new run name was used after fixing the shell transport.

The subsequent run g03_20261218_165542_s2_guided_retry used the same historical image, model and 12 symbolic conditions as pilot 001. Its system prompt named the valid order lookup and, for C3, the two dependent lookups. This is prompt-guided tool selection. The raw trace contains 32 valid returns from 40 attempted calls. The eight tool-based generations all exhausted the five-turn limit without a final instruction. C5 generated four texts, identical between G and G+ in each variant.

For C1 the model repeatedly requested the same already returned order. For C3 it could obtain the product and destination fields, then attempted an unregistered robot tool. This indicates a termination and tool-interface problem in this configuration. It does not establish that the model cannot solve the task. Test a separate text-submission tool, as permitted by the task, while retaining the free-output and guided evidence.

The pilot is exploratory and uses an exposed image. No physical episode, independent layout, or OpenVLA comparison was performed.
