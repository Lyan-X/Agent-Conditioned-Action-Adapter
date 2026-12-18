# Cross-skill S2 diagnostic

The fixed text-only and visual runs each contain 36 generations across three skills, C1/C3/C5, two variants and G/G+. Both use the same Fast-RUA-4B-SFT revision, greedy bfloat16 decoding and prompted tool guidance with a text submission tool. C1/C3 dispatch real local fixture functions. C5 supplies a scripted conversation. This scaffold is constructed for the study and does not measure the native Fast-RUA robot proxy.

The visual run adds one real procedural camera frame per skill. Each pair within a skill receives the same frame. The three scenes are different. No official initial states, S1 inference or physical outcomes are included. The alternate marked region has no visible marker. The drawer fixture treats a drawer as a destination, which is an artificial wording choice.

## Semantic review

Manual review was performed after observing the outputs. P means a complete operation with the correct target and destination. A means ambiguous or unverified additional detail. F means an incorrect destination or contradictory action. The review scripts pin the exact source bytes. These labels are exploratory.

| Input | Arm | P | A | F | Clean tool trace | P and clean |
|---|---|---:|---:|---:|---:|---:|
| Text only | G | 10/18 | 5/18 | 3/18 | 18/18 | 10/18 |
| Text only | G+ | 10/18 | 5/18 | 3/18 | 18/18 | 10/18 |
| Camera | G | 12/18 | 1/18 | 5/18 | 12/18 | 8/18 |
| Camera | G+ | 12/18 | 1/18 | 5/18 | 10/18 | 7/18 |

A clean trace requires the exact expected ordered lookups without errors and a completed response. The visual G and G+ runs recorded four and six tool errors respectively, including recovered invalid calls. Each arm completed 36/36 generations across the two conditions combined. Completion alone does not establish semantic accuracy or tool compliance.

For matched visual versus text-only cases, G had six gains and four losses in P, with eight ties. G+ had four gains and two losses, with twelve ties. The visual P gains coexist with worse tool compliance. There is one frame per skill, the judgments are post hoc, and the fixtures are synthetic. No independent-scene confidence interval or physical success claim is warranted.

The visual push C1 cases selected a bottle instead of the plate. Some correct drawer and push outputs followed an unregistered call. The C5 alternate-region response sometimes retained the previous stove destination. These failures remain in the denominators.

## Simple control

The deterministic T renderer executes the registered C1/C3 lookups and formats the fields using the operation in the user instruction. All 12 symbolic target and destination fields match the fixture by construction. This does not establish that a VLA can execute the resulting text. It also does not establish an advantage over a sufficiently strong language interface.

## Resources and evidence

The model ran on one preflighted RTX 4090 with verified physical EGL mapping. Generation time summed to 114.5 seconds for text-only and 127.2 seconds for camera inputs. Model loading took 5.94 and 5.69 seconds respectively. These figures exclude other overhead and are not end-to-end latency or peak-memory measurements.

The first text-only launch failed before model initialization because the remote Python interpreter received a base64 string as source. The empty stdout and a sanitized failure record are retained. The second launch decoded the bundle in memory. No project files were intentionally written to the server.

[Text protocol](CROSS_SKILL_S2_PROTOCOL.json) · [Visual protocol](CROSS_SKILL_VISION_PROTOCOL.json) · [Text review](S2_CROSS_SKILL_REVIEW.json) · [Visual review](S2_VISUAL_CROSS_SKILL_REVIEW.json) · [Structured control](S2_STRUCTURED_CROSS_SKILL.json) · [Camera provenance](figures/cross_skill_capture_001/README.md)
