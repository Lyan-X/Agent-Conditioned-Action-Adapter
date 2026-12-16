# Stage 1 results

The primary endpoint is success for both assignments in a matched scene pair. Each task and family has 20 pairs. Task 0 is exploratory because a pilot informed controller redesign. Task 1 was held out from training.

![Paired success](figures/pair_success.svg)

## Closed-loop results

| Interface | Task 0 tool | Task 0 history | Task 1 tool | Task 1 history |
|---|---:|---:|---:|---:|
| Current only | 0/20 | 0/20 | 0/20 | 0/20 |
| Rendered subgoal | 13/20 | 13/20 | 0/20 | 0/20 |
| Generated subgoal | 15/20 | 17/20 | 0/20 | 0/20 |
| Full text | 19/20 | 20/20 | 0/20 | 0/20 |
| Structured | 16/20 | 16/20 | 0/20 | 0/20 |
| Latent, four layers | 18/20 | 18/20 | 0/20 | 0/20 |
| Latent, last layer | 17/20 | 16/20 | 0/20 | 0/20 |

The table reports both-success counts over scene pairs. Episode successes, wrong placements, lift proxies, policy-step latency and first-action changes are in [METRICS.csv](../METRICS.csv).

## Paired differences

Differences are four-layer latent minus the named interface in percentage points. Intervals use 2,000 paired scene bootstrap resamples within each family with seed 7. Individual Wilson intervals are in the CSV. Bootstrap intervals can collapse at the boundary and do not establish equivalence.

| Comparator | Task 0 tool | Task 0 history | Task 1 tool | Task 1 history |
|---|---:|---:|---:|---:|
| Current only | +90.0 [+75.0, +100.0] | +90.0 [+75.0, +100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| Rendered subgoal | +25.0 [+0.0, +50.1] | +25.0 [+0.0, +50.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| Generated subgoal | +15.0 [-5.0, +35.0] | +5.0 [-15.0, +25.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| Full text | -5.0 [-20.0, +10.0] | -10.0 [-25.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| Structured | +10.0 [-15.0, +35.0] | +10.0 [-15.0, +35.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| Latent, last layer | +5.0 [-10.0, +25.0] | +10.0 [-15.0, +35.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| Latent, swapped | +90.0 [+75.0, +100.0] | +90.0 [+75.0, +100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |

## Live interface timing

The timer starts with an in-memory observation and resident models. It includes prompted agent generation, actual tool dispatch and any replay or generated subgoal. Camera acquisition and simulator reset are excluded.

![Latency](figures/latency.svg)

![Latency breakdown](figures/latency_breakdown.svg)

| Interface | Trials | Median s | p95 s |
|---|---:|---:|---:|
| Current only | 10 | 0.0030 | 0.0044 |
| Rendered subgoal | 10 | 1.2963 | 1.4599 |
| Generated subgoal | 10 | 1.9629 | 2.0797 |
| Full text | 10 | 1.2958 | 1.4024 |
| Structured | 10 | 1.2908 | 1.4159 |
| Latent, four layers | 10 | 1.5765 | 2.4150 |

## Offline action errors

Errors use normalized seven-dimensional actions at valid horizon positions. The same demonstration can occur in both context families.

| Interface | Task 0 MSE | Task 1 MSE | Task 0 gripper accuracy | Task 1 gripper accuracy |
|---|---:|---:|---:|---:|
| Current only | 0.05770 | 0.16108 | 98.9% | 88.2% |
| Rendered subgoal | 0.05622 | 0.20931 | 99.0% | 82.9% |
| Generated subgoal | 0.05712 | 0.21591 | 98.9% | 82.6% |
| Full text | 0.05673 | 0.19551 | 98.9% | 84.4% |
| Structured | 0.05584 | 0.22589 | 99.0% | 81.3% |
| Latent, four layers | 0.05688 | 0.19420 | 98.9% | 87.6% |
| Latent, last layer | 0.05609 | 0.18902 | 98.9% | 89.4% |

## Controls and limitations

Swapped contexts, irrelevant metadata, the last-layer ablation and the unguarded controller are included in the per-task summaries. The lift proxy requires sustained rise, gripper closure and end-effector proximity. It is not a contact measurement. Early uninstrumented jobs use verified repeat runs for this proxy.

The agent was prompted to call controlled tools. Both families share expert trajectories and the two tasks share object categories. All policies use one training seed and a task-specific release guard. The generated-subgoal comparison was added after the primary matrix was fixed.

[Task 0 summary](runs/STAGE1_task0_summary.json) · [Task 1 summary](runs/STAGE1_task1_summary.json) · [Timing](runs/G22_live_interfaces.json) · [Resources](runs/STAGE1_resources.json) · [Videos](VIDEOS.md)
