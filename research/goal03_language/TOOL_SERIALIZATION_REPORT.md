# Tool input serialization audit

The [CPU replay](TOOL_SERIALIZATION_RESULTS_003.json) reconstructed all 32 recorded C7/C8 generations and their tool traces. With Transformers 5.5.2, all 64 input token counts matched the logs. All 32 tool-result payloads appeared verbatim in the rendered prompts, and all 32 prompts after tool return contained the required numeric strings. The second environment failed while loading the processor. The [earlier attempt](TOOL_SERIALIZATION_RESULTS_002.json) also failed and the [first local check](TOOL_SERIALIZATION_FAILURE_001.json) recorded an encoding error.

This checks the reconstructed input path. Matching token counts do not prove identical token IDs or establish the original runtime version. Numeric string presence does not validate axis assignment, unit interpretation or model use. The original outputs still omit the numeric constraints. The replay used no model weights or GPU and did not open sealed scenes.

Run `python -B scripts/audit_goal03_tool_serialization_v3.py --check-only` to verify the locked inputs. Executing the replay requires the authorized server and private handoff path supplied at runtime. The [protocol](TOOL_SERIALIZATION_PROTOCOL_003.json) records the scope and limitations.
