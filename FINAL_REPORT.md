# Agent-Conditioned Action Adapter — Stage 1 technical report

**Research status** · Stage 1 simulation study, 2026-12-17. This report has not been peer reviewed. It documents a controlled test of a separately trained policy after actual tool returns.

## Question and contribution

Can a continuous-action policy use the contextual states of a robot-use agent when the present view and instruction do not identify the correct target? We test the question by changing an assignment or earlier inspection while keeping the initial view and robot state fixed.

The contribution is a reproducible handoff study combining executed Fast-RUA tool calls, audited post-return representations, paired counterfactual scenes, matched policy training, closed-loop controls and measured runtime costs. The scope is a sidecar with a waypoint controller. It establishes neither a new general principle of latent conditioning nor autonomous tool discovery.

ActMem already conditions an action expert on history-derived latent memory. Unified-RUA integrates tools and continuous trajectory generation. A planner-to-VLA study directly examines text content, format and planner outputs. The [method-level review](research/closest_work_analysis/README.md) also compares AgentMem, RoboLive, Emerge-ICL, In-Context VLA and VLA-Adapter. These precedents constrain the novelty claim.

## Method

Let \(C_t\) be the eligible harness record and \(I_t\) the agent's image. The processor constructs the actual model input \(X_t=T_\theta(I_t,C_t)\). The frozen backbone produces selected states \(Z_t^\ell=F_\theta^\ell(X_t)\) for layers \(\ell\in\{8,16,24,32\}\). The selected positions comprise the tool-return span and the last 12 prompt positions, with duplicates removed. Batched features have shape \(B\times L\times S\times2560\). Padding is masked. The external record influences the representation only when encoded in the model input. The implementation replays the full input without a KV cache.

The agent is prompted to call a registered tool. The harness parses the generated call, executes the controlled function and appends its actual result before replay. In the history family the later instruction refers to an earlier inspection. The model's reasoning mode is disabled in these captures. The experiment therefore measures tool and interaction history conditioning, with no independent evidence for free-form reasoning transfer. The captured context remains fixed during each rollout.

The sidecar projects agent states to width 128, adds layer embeddings and concatenates 64 current-image tokens. The robot state contains nine proprioceptive values, the previous gripper command and its capped duration. Eight state-conditioned queries cross-attend to the memory in a two-layer, four-head Transformer decoder. The head predicts eight Cartesian goals and gripper logits.

For goal \(g_h\) and end-effector position \(p_h\), the controller produces

\[
a_h^{xyz}=\operatorname{clip}((g_h-p_h)/0.05,-1,1).
\]

Rotation commands are zero and the gripper command is \(\tanh(b_h/2)\). The chunk uses a simple position update. Rollouts execute the first action and replan. The shared release guard uses commanded closure, observed end-effector motion and predicted waypoint error. It releases after at least 12 closed steps, 0.06 m horizontal transport, 0.045 m descent from the observed peak and three consecutive near-goal checks within 0.025 m. Once released, it keeps the gripper open. This task-specific controller is applied to all guarded arms.

The training targets recover constant expert goals from unsaturated translation coordinates and proprioception within each scripted phase. Training minimizes masked normalized goal MSE plus 0.15 times binary gripper cross-entropy. The expert uses simulator object poses to generate demonstrations. Policies never receive those poses.

## Benchmark and controls

The two LIBERO-Spatial scene tasks are recast as paired two-bowl placements. In the tool family the assignment lookup changes. In the history family the earlier inspected bowl changes. Each pair fixes the current observation, state and current instruction while changing the correct target. The model is explicitly prompted to call the tool. The controlled registry and inspection catalog provide the relevant descriptor.

Task 0 contains 50 scenes split into 24 training, six validation and 20 test scenes. Its 100 scripted demonstrations all succeeded. G4 executed 200 calls across the two families. Task 1 is held out from training. Of 48 expert attempts in 24 prespecified scenes, 44 succeeded. Twenty complete scene pairs remain per family. Four failed expert attempts and excluded singletons remain in the audit. The first two task-1 scenes were inspected for expert feasibility. A task-0 pilot informed the controller redesign, making its test estimate exploratory.

Each informed arm starts from the same executed evidence. The rendered subgoal is a deterministic sentence based on the observed descriptor. The generated subgoal uses a second frozen-model generation after the actual return. Outputs are retained without filtering. Full text includes the recorded interaction, and the structured arm receives the descriptor as a two-value field. The latent arm receives the selected states. The current-only policy uses image and robot state without an explicit context input. The text encoders are trained from scratch and latent features come from a pretrained model. Parameter counts and compute differ.

The training recipe uses seed 7, 60 epochs, batch size 64, stride four, AdamW with learning rate 0.0003 and weight decay 0.0001, cosine scheduling and validation-loss selection. The four original waypoint arms contain 795,172 current, 801,316 text, 795,428 structured and 1,106,468 latent parameters. The rendered subgoal has 801,444 parameters. The last-layer ablation has 1,106,468 parameters.

A placement requires the target bowl to be within 0.06 m horizontally of the plate and within a height difference of −0.01 to 0.10 m. Ten consecutive checks with an open gripper command define stable success. Each rollout has a 180-step limit. Pair success requires both assignments to succeed. Differences use 2,000 paired scene bootstrap resamples within task and context family with seed 7. The intervals describe scene variation for a single trained checkpoint per arm.

Swapped context tests target sensitivity. An irrelevant audit marker tests nuisance sensitivity after real tool re-execution. The last-layer and no-guard ablations isolate components of the implementation. The evaluator-only lift proxy requires a rise of at least 0.04 m, a closed gripper and end-effector proximity for three checks. It does not measure physical contact. For early rollouts without this instrumentation, a repeat is attached only when episode keys, steps, outcomes and first actions agree.

## Results

The fixed matrix contains 18 jobs and the generated-subgoal comparison adds two. Each job contains 80 episodes. Each task and context family has 20 matched scene pairs. The 1,600 evaluated episodes include repeated scenes, shared demonstrations and control conditions. They are not 1,600 independent samples.

| Interface | Task 0 tool | Task 0 history | Task 1 tool | Task 1 history |
|---|---:|---:|---:|---:|
| Current only | 0/20 | 0/20 | 0/20 | 0/20 |
| Rendered subgoal | 13/20 | 13/20 | 0/20 | 0/20 |
| Generated subgoal | 15/20 | 17/20 | 0/20 | 0/20 |
| Full text | 19/20 | 20/20 | 0/20 | 0/20 |
| Structured | 16/20 | 16/20 | 0/20 | 0/20 |
| Latent, four layers | 18/20 | 18/20 | 0/20 | 0/20 |
| Latent, last layer | 17/20 | 16/20 | 0/20 | 0/20 |

The endpoint is the number of scene pairs in which both assignments succeed. On task 0, latent minus full text is −5 percentage points for tools with a paired 95% interval of [−20, 10] and −10 for history with [−25, 0]. Latent minus generated subgoal is +15 [−5, 35] and +5 [−15, 25] respectively. Latent minus structured is +10 [−15, 35] in both families. The last-layer differences are +5 [−10, 25] for tools and +10 [−15, 35] for history. The intervals are pointwise and do not adjust for multiple comparisons.

The task-0 swapped latent control completed zero pairs in both families. The irrelevant audit marker changed tool pair success from 18/20 to 10/20, while history changed from 18/20 to 19/20. The unguarded latent policy completed one of 80 task-0 episodes and zero pairs. The guarded policy completed 76 of 80 episodes. The guard materially affects the outcome.

Task 1 had zero successful pairs for every interface, including the generated subgoal. The latent policy completed 5/40 episodes in each family. Its swapped control completed 15/40 in each family, with zero pairs in both cases. The normal latent route had 20 episodes without a detected lift, 15 wrong first lifts and five correct first lifts in each family. This pattern also appeared with text and structured inputs. The post hoc analysis found first-action target translation MSE of 0.532 for tools and 0.515 for history, compared with about 0.003 in task 0. First-action ranking and lift are diagnostic proxies and do not establish a single cause.

A zero count of 20 pairs has a pointwise Wilson 95% upper bound of 16.1%. Paired bootstrap differences can collapse to zero when all observed pairs fail. Such intervals do not establish equality or successful transfer. [Full results](research/STAGE1_RESULTS.md) include all paired differences, offline action errors and timing. [Metrics](METRICS.csv) contains the pointwise Wilson intervals, episode counts and failure categories.

Live timing used ten trials per interface with resident models. Median and p95 observation-to-action times were 1.2958 s and 1.4024 s for full text, 1.5765 s and 2.4150 s for latent, and 1.9629 s and 2.0797 s for generated subgoal. Latent had the lower median than a second generation, while its observed p95 was higher. It was slower than full text at both reported percentiles. The [latency breakdown](research/figures/latency_breakdown.svg) uses per-trial stage means.

Teacher-forced normalized action MSE for latent was 0.05688 on task 0 and 0.19420 on task 1. Current-only was 0.05770 and 0.16108. Offline error does not measure stable placement. The [training curves](research/figures/stage1_training.svg) show the selected checkpoints. G19 and G20 literal descriptor agreement is reported separately. Missing literal phrases can be valid paraphrases.

[Recorded tool calls](research/runs/STAGE1_video_tool_traces.json) and [annotated comparisons](research/VIDEOS.md) link the actual simulator clips to their context. The annotated videos align recordings at rollout start and hold the final frame of shorter clips. The unannotated clips remain available.

## Interpretation and hypothesis decisions

- H1, context grounding. Task-0 swaps changed successful behavior and target selection. Task 1 did not demonstrate reliable grounding.
- H2, interface effectiveness. The latent route produced successful task-0 pairs. Full text matched or exceeded its observed rate, and the paired intervals do not establish a latent advantage. Task-1 transfer failed.
- H3, context-dependent manipulation. Both tool and history interventions changed the correct action at fixed initial observations. Task-0 latent pair success supports use of that context within this controlled setting. The shared trajectories and related tasks limit generalization.
- H4, efficiency. Latent replay reduced median latency relative to a second generated subgoal in this implementation. Full text was faster, and generated subgoal had a lower measured p95 than latent. Ten trials per route are insufficient for a stable tail estimate.
- H5, compatibility. The frozen-agent regression passed on the tested input and tool path. No broad autonomy or language-quality claim follows from that check.

The four-layer and last-layer results overlap substantially in paired uncertainty. The study does not establish the best adapter architecture. A last-layer projection or MLP comparison remains untested. Fast-RUA supplies a tool-generating language route, and no comparable native eight-by-seven continuous action head was evaluated.

## Agent compatibility

G11_002 hashes all frozen model parameters before and after a sidecar optimizer step. The hashes match. Fixed-input logits have maximum absolute difference zero, and greedy tool generation is identical. The sidecar has gradients and the agent has none. These checks support preservation of the tested path. They do not establish unchanged behavior across all tasks or autonomous multi-turn reasoning.

## Resource and reproducibility record

The 30 recorded matrix and supplemental jobs all exited successfully. Their resource-wrapper wall times sum to 3.675 hours. The sampled peak device memory was 11,091 MiB on a single RTX 4090. This total excludes earlier collection, training and diagnostic work. The project occupied about 16.52 GB decimal at the final storage check, below the 20 GiB budget. Shared system configuration and other users' jobs were left unchanged.

Seven inference-only policy exports passed strict loading and identical CPU probes against the training checkpoints. The [export manifest](research/runs/STAGE1_policy_exports.json) records source and export hashes. The [stage release](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.6-comparison) provides the policy archive. It excludes the frozen backbone, optimizer state, raw demonstrations and simulator assets. The archive SHA-256 is 17aa44322334d933688afe2db1e42f2385df0f08b117d4d793c9fbef7042123e.

The source map resolves 13 original rollout source hashes and two diagnostic-repeat hashes to public snapshots. Seven early original runs lack source hashes. The matching snapshot for the simulator adapter was committed after execution to preserve an extra trailing newline. The original run reports and timestamps remain unchanged.

The [reproduction guide](research/REPRODUCTION.md) specifies the pinned model, simulator and dependencies, collection commands, training and evaluation. The [policy artifact guide](research/POLICY_ARTIFACTS.md) describes strict-load verification and separates exported sidecar hashes from the training checkpoint hashes. The [source revision map](research/runs/STAGE1_source_revisions.json) links recorded source hashes to Git history. Early runs without source hashes are explicitly marked. [Public per-episode reports](research/runs) preserve success, timing, first actions and diagnostics. Raw logs, third-party weights and simulator assets are excluded.

## Limitations and next decision

The two task scenes share object categories and the placement objective. Both context families reuse the same expert trajectories. Tools return controlled information, and the history prompt specifies the prior inspection. The comparison uses a task-specific release guard and one training seed. The text encoder is trained from scratch. The agent states are replayed once and held fixed, so the study does not test online reasoning during control. Live timing excludes camera acquisition, reset and model loading. It includes actual prompted generation, tool dispatch and any additional replay or subgoal generation.

The [next research decision](NEXT_RESEARCH_DECISION.md) identifies the most informative follow-up. The [negative-results record](research/NEGATIVE_RESULTS.md) preserves failed pilots and measured failure categories. The [research timeline](research/RESEARCH_TIMELINE.md) links the public versions and distinguishes proposal, document and public dates.
