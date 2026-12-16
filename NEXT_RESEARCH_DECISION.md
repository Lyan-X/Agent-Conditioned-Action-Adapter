# Stage 1 research decision

## Decision

Retain the controlled handoff benchmark and the observed task-0 result. The current evidence does not support a general advantage for latent conditioning. All interfaces failed to complete a pair on task 1, and full text had the highest observed task-0 pair success. The [technical report](FINAL_REPORT.md) and [failure analysis](research/runs/STAGE1_failure_analysis.json) document the evidence.

## Next experiment

Register new scene tasks before any further tuning. Include changes in object arrangement and camera geometry with enough independent scenes to separate visual transfer from target selection. Keep a new held-out set untouched by controller selection. Record the exact agent input and tool result for every pair.

Train with several independent seeds and compare a stronger pretrained text encoder under a reported compute budget. Add a last-layer projection or MLP alongside the existing last-layer and four-layer cross-attention routes. Audit the paired first-action direction and lift proxy before interpreting placement outcomes.

Measure a cached handoff as a separate implementation if the backbone permits it. Include model generation, tool dispatch, cache construction and action inference in the timing. The present full replay was slower than full text at the median.

These are proposed experiments. The stage 1 test scenes remain fixed for any retrospective analysis. Formal paper submission and project-wide licensing remain subject to separate authorization.
