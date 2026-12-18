# Extended S2 diagnostic — fixed before execution

This is an exploratory language-only audit. It uses four previously exposed Stage 1 images, indices 30–33, each with both expert outcomes previously recorded as successful. Their image hashes are recorded in the session and generation rows. These are not independent new or sealed test scenes.

For each image use symbolic C1 direct field, C3 order plus product and destination lookups, and C5 history correction. Each has two opposing target variants, the same final instruction and image, and both G and G+. The fixed configuration uses the existing 4B checkpoint, greedy bfloat16, at most five turns, 192 new tokens per turn, prompt-guided lookup names, and the text-only submit_instruction tool. No manual correction of model output is allowed. This gives 48 planned generations.

Record all tool calls, errors, raw output, token counts, tool time, model time, completion status and image hash. Review target identity, placement, and latest correction separately. The lexical screen is only a preliminary aid. Count failures and unfinished generations in the denominator. Compare G and G+ by matched image and target. The same images and symbolic examples recur across conditions, so no independent-scene significance claim is warranted.

The submission tool only accepts text and does not actuate a robot. Tool names are prompted and therefore cannot measure unprompted tool discovery. No VLA execution or hidden-state interface is tested. No further prompt changes follow from this pilot without a new named diagnostic.
