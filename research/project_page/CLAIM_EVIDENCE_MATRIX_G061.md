# Goal 06.1 · Public claim–evidence matrix

| Claim | Evidence | Boundary |
|---|---|---|
| Agent states influenced target selection in the original prototype | [Stage 1 results](../STAGE1_RESULTS.md), [metrics](../../METRICS.csv) | Task 0, shared waypoint controller and release guard; one training seed |
| Full text had the highest observed Task 0 paired counts | [Stage 1 results](../STAGE1_RESULTS.md) | Hidden 18/20 for tool and history, full text 19/20 and 20/20 |
| Cross-layout transfer was difficult | [Stage 2 acceptance](../stage2/ACCEPTANCE.md), [report](../stage2/REPORT.zh-CN.md) | Task 1 had zero paired successes for all compared interfaces |
| Target choice and execution differ | [Execution traces](../stage2/runs/stage2_execution_traces_001.jsonl.gz), [diagnostic summary](../stage2/runs/stage2_execution_diagnostic_summary_001.json) | The figure uses a no-guard pair, and categories alone do not identify causes |
| OpenVLA-OFT native and integrated evaluations scored 19/20 | [Goals 03–05 report](GOAL03_05_PUBLIC_REPORT.md) | Ten Spatial tasks and two initial states per task |
| Raw and normalized agent language scored 1/20 and 19/20 | [Goals 03–05 report](GOAL03_05_PUBLIC_REPORT.md), [prompt audit](../../docs/data/prompt_audit.json) | Normalization was post-hoc on exposed development settings |
| Four layouts contain eight expert demonstrations | [Goals 03–05 report](GOAL03_05_PUBLIC_REPORT.md), [media manifest](MEDIA_MANIFEST.json) | Scripted experts, two training and two development-validation layouts |
| Visible-plate human language scored 1/2 episodes and 0/1 pairs | [Goals 03–05 report](GOAL03_05_PUBLIC_REPORT.md) | One development layout |
| The two Stage 2 HD clips are frozen-policy CPU reproductions | [Replay audit](REPLAY_AUDIT_G061.md), [media manifest](MEDIA_MANIFEST.json) | Close decoded observations and matching episode fields; original full trajectories unavailable |
| Residual is a research concept with a language path and a supplementary representation | [Public concept page](../../docs/residual/index.html) | No private implementation or results are released |

No evidence here establishes universal hidden-state superiority, free-form reasoning transfer or real-robot performance.
