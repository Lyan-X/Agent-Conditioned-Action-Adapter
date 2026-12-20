# Development context diagnostics 001

## Scope

Four exposed LIBERO-Spatial layouts, tasks 3, 5, 6 and 7 at state 0, were captured with matched observations and different target predicates. Each layout has two target variants and three context families, C1 orders, C3 composed lookups and C5 updated history. The [manifest](DEVELOPMENT_001_MANIFEST.json) records state, observation, relation and image fingerprints. The [exclusion file](DEVELOPMENT_001_EXCLUSIONS.json) covers registered evaluation layout IDs only. Cross-project physical equivalence and complete state exclusions remain unverified. No independent holdout claim is made.

The [protocol](DEVELOPMENT_CONTEXT_PROTOCOL.md) defines the original arms. The same pinned OpenVLA-OFT checkpoint and controller were used throughout. The language model used real images, guided tool selection and a text submission tool. Both G and G+ include tool guidance. G+ adds a request to preserve constraints. All generated text and tool errors are retained.

## Findings

The [S2 stream](runs/openvla_development_001_S2.jsonl.gz) contains 24 generations per prompt. A post-hoc literal screen found complete target and destination text in 18/24 G and 20/24 G+. G had two turn-limit failures, three partial texts and one wrong target. G+ had three partial texts and one wrong target. The [analysis](DEVELOPMENT_001_PRELIMINARY_ANALYSIS.json) reports strict dependency-linked traces and per-family counts. Strict traces passed 20/24 for each prompt. Valid required calls were 40/42 G and 32/36 G+, counting repeated calls in the denominator. The screen covers the fixed descriptions in this run and is not a general semantic evaluator.

The [U](runs/openvla_development_001_U.jsonl.gz), [F](runs/openvla_development_001_F.jsonl.gz) and [T](runs/openvla_development_001_T.jsonl.gz) rollouts each completed 24 episodes with zero task successes and 24 timeouts. F used the correct complete instruction in the form ?Move ... onto the plate.? T executed the registered deterministic lookups and rendered the same text. Their text and numeric action traces matched in 24/24 pairs at 1e-6. The 24 episodes per arm share four layouts and three families.

A post-hoc [official wording pilot](runs/openvla_development_001_P.jsonl.gz) used ?pick up ... and place it on the plate? on eight matched target variants. It achieved 5/8 successes, 4/4 original target variants and 1/4 alternate target variants. The three failures reached the other target goal. For the four original targets, the text, initial observations and executed traces matched the earlier [native B1](runs/openvla_native_001_B1.jsonl) at 1e-6. The comparison changes wording, capitalization and punctuation together. It does not isolate a single token or establish why alternate targets failed.

The earlier online lift summary used object heights before stabilization. The analysis recomputes lift against the final stabilization observation, requiring a grasp proxy and a 3 cm height increase. Raw telemetry is unchanged. Approach, contact, grasp, lift and placement remain simulator proxies. Ties are marked ambiguous.

## Limits and next checks

The checkpoint was trained on the official task distribution, and these development variants are exposed. The pilot does not establish generalization or a hidden-state advantage. A correct full text may fail under a prompt format outside the checkpoint's training distribution. A syntax-only normalization of real generated text is an additional control, with no access to reference targets. It preserves unsupported text unchanged. Its results are tracked separately.

Each compressed stream has a sibling manifest with the private source hash, sanitized JSONL hash and compressed hash. Raw machine metadata and exception messages remain private. Recompute the analysis with the commands below from the repository root with src on the Python path.

~~~text
python -B -m acaa_goal03.context_analysis --output <new-analysis.json>
python -B -m acaa_goal03.context_analysis --probe --output <new-probe-analysis.json>
~~~

The layout bootstrap is descriptive, with four shared clusters. Episode times include simulator telemetry. S1 policy time excludes S2 generation and is not end-to-end first-action latency.
