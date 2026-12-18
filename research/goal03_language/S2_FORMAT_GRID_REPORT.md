# Fast-RUA tool-format guidance intervention

## Design

The [protocol](S2_FORMAT_GRID_PROTOCOL.json) and source hashes were committed before this run. The intervention adds an explicit example of the registered tool-call format. The original prompts, parser, outputs and earlier run remain preserved. The same four ID mappings, three fixed procedural frames, two goal variants and G/G+ arms produced 48 new generations. The model and decoding settings were unchanged.

The primary endpoint requires all three correctly ordered lookups, correct argument propagation and no invalid calls. Semantic labels were assigned after reading the outputs. P means the requested symbolic goal was complete, A ambiguous and F incorrect. The labels do not establish visual grounding or execution.

## Results

| Arm | Original strict chain | Guided strict chain | Original P | Guided P | Original P and strict | Guided P and strict |
|---|---:|---:|---:|---:|---:|---:|
| G | 16/24 | 24/24 | 20/24 | 16/24 | 12/24 | 16/24 |
| G+ | 8/24 | 24/24 | 22/24 | 16/24 | 8/24 | 16/24 |

The original arms recorded 8 and 16 invalid calls. The guided arms recorded none. All 48 guided responses completed. Each guided arm had four ambiguous and four incorrect responses. The pick outputs omitted the source distinction or used the source location as the destination. The drawer and push outputs matched the symbolic rubric in all eight cases per arm.

In G, semantic transitions were 16 P to P, four P to A, one A to F and three F to F. In G+, they were 16 P to P, four P to A, two P to F, one A to F and one F to F. Each paired strict transition was either unchanged or improved.

## Interpretation and limits

The format example improved tool-call compliance on these fixed inputs, while complete textual goals fell from 42/48 to 32/48. The example may affect generation as well as formatting. Repeated ID mappings share three images and goal templates, and the semantic review is post hoc. These observations do not estimate independent-scene success or establish a causal mechanism for the semantic change. No S1 rollout was run.

The run recorded 244.586 seconds of model generation and 5.690 seconds of loading. Timing excludes other overhead and is not a controlled speed comparison. The checked GPU returned to 18 MiB and 0% utilization at the subsequent observation. No model was deployed to the server.

[Raw generations](runs/g03_20261218_232408_s2_format_grid_repeat.jsonl) · [Paired audit](S2_FORMAT_GRID_REVIEW.json) · [Semantic annotations](S2_FORMAT_GRID_SEMANTICS.json) · [Original pilot](S2_ID_GRID_REPORT.md)

## Reproduction

Use the [reproduction guide](REPRODUCTION.md) for the launcher and offline review. The annotation code accepts only the exact recorded raw source hashes. A new run needs a new review. The server launcher must pass the shared storage and idle GPU checks before loading.
