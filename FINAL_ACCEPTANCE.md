# Stage 1 acceptance record

The evidence is ready for user review. The study is a controlled simulation study and has not been peer reviewed.

| Criterion | Evidence | Status |
|---|---|---|
| Related-work audit | [Method review](research/closest_work_analysis/README.md) | Complete |
| Real agent backbone | [Pinned backbone](research/BACKBONE_SELECTION.md) and [G1](research/runs/G1_20261216_008.json) | Complete |
| Actual tool interaction | [Tool traces](research/TOOL_TRACE.md) and [video traces](research/runs/STAGE1_video_tool_traces.json) | Complete with prompted calls |
| Contextual states | [Methods](research/STAGE1_METHODS.md) and [source map](research/runs/STAGE1_source_revisions.json) | Complete |
| Learned adapter | [Implementation](src/acaa/adapter/model.py) and [waypoint policy](scripts/waypoint_runtime.py) | Complete |
| Training and reload | [Export manifest](research/runs/STAGE1_policy_exports.json) and [policy guide](research/POLICY_ARTIFACTS.md) | Complete for seven policies |
| Two context families | [Benchmark](research/BENCHMARK.md) | Complete |
| Closed-loop simulation | [Results](research/STAGE1_RESULTS.md) and [recordings](research/VIDEOS.md) | Complete |
| Interface comparison | [Paired results](research/STAGE1_RESULTS.md) | Complete |
| Counterfactual pairs | [Task 0](research/runs/STAGE1_task0_summary.json) and [task 1](research/runs/STAGE1_task1_summary.json) | Complete |
| Success and latency | [Metrics](METRICS.csv) and [live timing](research/runs/G22_live_interfaces.json) | Complete |
| Failure analysis and ablations | [Failure analysis](research/runs/STAGE1_failure_analysis.json) and [negative results](research/NEGATIVE_RESULTS.md) | Complete |
| Technical manuscript | [Stage 1 PDF](paper/Agent-Conditioned-Action-Adapter_stage1.pdf) and [LaTeX](paper/main.tex) | Complete for internal review |
| Reproduction and provenance | [Reproduction](research/REPRODUCTION.md), [checksums](checksums.sha256) and [public run records](research/runs) | Complete with the limitations below |

The original source hashes were not recorded for seven early rollouts. Two diagnostic repeats were checked against the original outcomes before attachment. Raw simulator assets, model weights, demonstrations and private logs are excluded from the repository. Reproduction requires separately acquired external assets. The released policy archive contains the project-trained sidecars only.

The controlled task-0 results support context use. Task-1 pair success was zero across all tested interfaces. The study does not establish autonomous tool discovery, free-form reasoning transfer, a general latency advantage or the best possible adapter.

User acceptance, formal submission and project-wide licensing remain separate decisions.
