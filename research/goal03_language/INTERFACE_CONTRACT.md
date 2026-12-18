# Local interface handoff

The S1 bridge receives an RGB third-person image, wrist RGB image, eight-dimensional normalized proprioception and a text instruction. The official upstream functions own preprocessing, normalization, action unnormalization and gripper conversion. The policy predicts an eight-by-seven action chunk. These contracts are based on the pinned source and await a real model run.

The S2 language record includes case ID, arm, raw generated turns, tool names and arguments, actual tool results, final text, status, token counts and timings. Downstream replay may use only completed final text. A failed generation remains an end-to-end failure and must be reported. Record a separate F or minimal-repair diagnostic without modifying the G record.

For future ACAA-Residual comparison, agree on the same S1 checkpoint, image processing, action contract, control frequency, scene IDs and budget. Share only the approved interface schema and hashed exclusions after checking them. The current symbolic pilot images are historical and cannot serve as new held-out scenes. No new hidden-state model is trained here.
