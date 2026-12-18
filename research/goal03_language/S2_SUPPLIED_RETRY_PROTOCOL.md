# Supplied transcript retry diagnostic

After observing 32 unregistered robot calls in supplied-transcript run 001, run a separately named diagnostic with the same image, case, prompt, provided lookup transcript, model, decoding and submission schema. Allow up to five turns, as in the interactive G/G+ scaffold. Each unregistered call receives the same error message and is never executed. A valid text submission ends the run.

The predeclared matrix is the same 32 cases. Count every attempt, final status, tool name, and token and time totals. Compare with the single-turn failure and the original G/G+ records by image, family, variant and prompt strength. This post hoc recovery study tests the effect of feedback and extra turns together. Repeated exposed images do not provide independent generalization evidence.

Use the same model and image SHA-256 checks and one idle 4090 preflight. Stream results to D: without writing server artifacts. Keep raw failures and do not execute generated robot calls. Review novel text explicitly before assigning semantic scores.
