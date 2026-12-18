# Plain-text supplied-context diagnostic

After runs 001 and 002 repeatedly produced unregistered robot calls, test a separately named plain-text condition. The same four historical images, C1 and C3, two target variants and two prompt strengths give 32 generations. Retain both earlier failed runs.

The deterministic tool functions produce the ordered legal lookup results. Present those records in the user message as text, with no tool-call history and no registered tool schema. Request one complete English instruction and disallow code, coordinates and tool calls. This changes the presentation and response contract together. It provides a language-only diagnostic, not a replacement for G/G+ or a physical success measure.

Use the same pinned model, bfloat16 greedy decoding and 192-token limit. Record the raw text, status, token counts and timing. A tool call or malformed output is a failure. Require the same image and model hashes and single idle GPU check. Review new language explicitly after execution. No independent or sealed scenes are opened.
