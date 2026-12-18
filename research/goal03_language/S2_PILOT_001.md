# Fast-RUA visual language pilot 001

Status: exploratory, completed. Evidence is the unedited generation record in runs/g03_20261218_164000_s2_visual_pilot.jsonl. The model is Fast-RUA-4B-SFT revision 80e4eac50d9a9a63e3c828af3ab6b6ec41c4d101, with SHA-256 recorded in the session row. Greedy bfloat16 inference used one RTX 4090. The image is a previously exposed historical scene, fingerprinted in the session row. The pilot is not a new physical layout or a closed-loop VLA result.

Twelve generations covered one symbolic pair each for C1, C3 and C5, with G and G+. Eight C1/C3 runs reached the five-turn limit. Their 40 attempted tool calls were invalid and no tool result was successfully returned. Examples include placeholder function names and unknown order IDs. Four C5 runs completed text generation. Two repeat an instruction to move the nearest bowl away from the plate, which conflicts with placement. Two identify the farther bowl and say to move it toward the plate without explicitly stating placement. Review those raw outputs before semantic scoring. G+ did not change the observed final texts in this tiny pilot.

The result exposes tool-interface and prompt-following problems in this scaffold. It does not estimate general agent competence or downstream success. The lexical screen is a conservative aid and cannot replace manual semantic review. Investigate explicit tool contracts in a separately labeled prompted diagnostic, preserving this run and its original code. No simulator, OpenVLA, or hidden-state method was evaluated here.

Model loading took approximately 5.53 seconds after imports and hash verification. Per-generation model time and tool time are in the run records. Times exclude model load unless reported separately.
