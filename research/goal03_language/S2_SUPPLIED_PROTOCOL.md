# Supplied tool-transcript intervention

This exploratory intervention is fixed before execution. It reuses the four historical images, C1 and C3, both variants, and G/G+ prompt strengths from the extended pilot. There are 32 new generations. The original G/G+ outputs remain unchanged.

For each case, execute the deterministic legal lookup functions and insert the actual ordered tool-call and return transcript into the model conversation. The model receives only a text-submission tool and generates one final instruction. The prompt explicitly states that the lookup results are complete. This condition is named S/S+. It tests language production with supplied correct retrieval. It also changes tool availability and the prompt, so S−G is a compound intervention rather than a pure estimate of tool reasoning.

Use the same frozen 4B checkpoint, bfloat16 greedy decoding and 192-token limit. Check image and model SHA-256 and require one idle RTX 4090 with no compute process immediately before loading. No rendering, model download, training or physical rollout occurs. Stream output to D: and keep private paths and raw hardware identifiers out of committed results.

Record all generations and tool submissions. Review target identity and explicit placement using the extended pilot rubric, retaining wrong, ambiguous and missing outputs. Report each family and prompt strength. Repeated images are not independent evidence. Any new wording requires explicit review. Do not repair the original G results or treat S as an end-to-end success rate.
