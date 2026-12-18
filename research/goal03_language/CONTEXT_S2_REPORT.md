# Symbolic context S2 diagnostic

The [protocol](CONTEXT_S2_PROTOCOL.json) fixed eight task families, one shared development seed, two variants and two prompts. The model received a text inventory, dialogue and registered tools. It received no camera image or privileged goal labels. The [raw run](runs/g03_20261219_context_suite_s2_001.jsonl) contains all 32 generations and tool responses. The model was loaded on one preflighted idle GPU. Generation took 108.742 s and loading took 5.673 s. These timings exclude transport and other overhead.

## Results

| Measure | G | G+ |
|---|---:|---:|
| Completed text | 16/16 | 16/16 |
| Manually complete text | 12/16 | 10/16 |
| Exact canonical tool order | 15/16 | 12/16 |
| Dependency-valid tool chain | 16/16 | 14/16 |
| Complete text and dependency-valid chain | 12/16 | 10/16 |
| Raw trace matches | 16/16 | 16/16 |

The dependency check permits product and destination lookups to commute after their parent result. The canonical-order count keeps the original reference ordering. Both G+ C3 cases made invalid lookups and described both object-destination pairs. Both prompts omitted the numeric height interval in all C7 cases and the exclusion rectangle in all C8 cases. The route name alone does not convey the tool result to a downstream policy without that tool.

The [manual review](CONTEXT_S2_REVIEW.json) and [recomputed results](CONTEXT_S2_RESULTS.json) preserve all labels and paired outcomes. Review was performed after generation. G+ had zero gains and two losses on the joint measure. One shared symbolic scene cannot establish a general prompt effect. No robot policy was evaluated.

The [deterministic T baseline](CONTEXT_T_BASELINE.json) rendered and parsed all 64 development cases, including numeric constraints, using the same task schema. This is a constructed text round trip. It does not establish physical feasibility or execution success.
