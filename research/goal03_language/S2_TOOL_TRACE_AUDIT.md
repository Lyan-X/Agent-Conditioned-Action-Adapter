# Fixed S2 tool-trace audit

The [trace audit](S2_TOOL_TRACE_AUDIT.json) re-parses 168 recorded generations from four frozen runs. Across 582 XML tool calls, the recorded arguments and parsed raw calls matched, with no parser errors or extra XML content. This is a trace integrity check. It does not establish that the requested calls were useful, or that their language was correct.

The [paired analysis](S2_JOINT_AUDIT.json) joins the same 48 fixed ID-grid cases before and after format guidance. A joint pass requires both the previously reviewed complete text and the exact, ordered, linked lookup chain.

| Arm | Joint before | Joint after | Gains | Losses |
|---|---:|---:|---:|---:|
| G | 12/24 | 16/24 | 8 | 4 |
| G+ | 8/24 | 16/24 | 8 | 0 |
| Combined | 20/48 | 32/48 | 16 | 4 |

Strict chains improved from 24/48 to 48/48 while complete text fell from 42/48 to 32/48. The intervention changed the prompt and the text-generation behavior. Labels were post-hoc and the cases reuse three images, so these are descriptive paired counts. No robot policy was evaluated.
