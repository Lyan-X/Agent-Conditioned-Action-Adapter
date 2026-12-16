# Paired LIBERO benchmark

## Scope and data

The benchmark uses LIBERO-Spatial tasks 0 and 1 as scene sources. Both are recast as controlled two-bowl placement tasks. A fixed current instruction and identical initial RGB and proprioception are paired with two different assignments.

In the tool family a prompted agent executes a lookup against a controlled assignment registry. In the history family an earlier request leads to an actual inspection call and a later instruction refers to the previously inspected bowl. The tools check the scene catalog and associated image. The task information is intentionally controlled, and the agent is prompted to call the tool.

G3 contains 100 successful scripted demonstrations in 50 task-0 scenes. The split is 24 training, six validation and 20 test scenes. G4 executed 200 tool calls and captured post-return states. Both context families reuse the same expert trajectories.

G8 collected 48 task-1 demonstrations over 24 prespecified scenes. Forty-four succeeded. Four failed during expert transfer and are retained in the audit. G9 captured 88 calls for successful demonstrations. Twenty scenes contain both successful assignments and form complete pairs in each family. Singletons are excluded from paired evaluation. Task 1 is never used for training. Its first two scenes were inspected for expert feasibility.

## Inputs and controls

The expert uses simulator object poses. Policies receive the current 64 × 64 RGB view, nine proprioceptive values, previous gripper command and its duration, plus their assigned context. No object poses enter the policy. The frozen Fast-RUA states use layers 8, 16, 24 and 32 over the tool-return span and the last prompt tokens. Context is captured at handoff and held fixed during control.

Compare current-only, a deterministic textual subgoal, full recorded text, structured descriptor and latent states. A last-layer ablation uses layer 32 only. Swapped context tests the opposite assignment. G10 re-executes recorded calls with an irrelevant audit marker, verifies the original token hashes and replays the modified inputs. The marker is balanced by scene and independent of target.

## Metrics

A placement is within 0.06 m horizontally of the plate and has a height difference between −0.01 and 0.10 m. The final evaluation requires an open command and ten consecutive successful checks. Pair success requires both assignments to succeed. Report episode success, pair success, wrong targets, action changes, per-episode latency and paired bootstrap intervals within each family.

The task-0 pilot informed controller redesign, so task-0 test results are exploratory. Task 1 holds out a scene task but shares objects and the same controlled goal. These experiments do not establish general robot autonomy.

## Reproduction

Use a configured LIBERO runtime and the separately acquired pinned Fast-RUA checkpoint. The tested LIBERO source matched [upstream revision 8f1084e](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01), with robosuite 1.4.1, MuJoCo 3.3.0 and NumPy 1.26.4. The task-0 BDDL SHA-256 is 9b59eb1287802868ad9bc78d58e6d36d4ba31134e679cfdbdf4b0feb660c959b. Its initial-state file SHA-256 is cbbc73792ce546c9bec181fd328a411d3183074840b282671dee481511381d0a.

Run the simulator interpreter for collection and the isolated model interpreter for capture and training. The simulator subprocess must inherit the configured LIBERO import and rendering environment. Check GPU occupancy before each job and use new output directories.

```bash
python scripts/collect_demos.py --task 0 --output outputs/demos --first 0 --last 50
.venv/bin/python scripts/capture_context.py --model models/Fast-RUA-4B-SFT --demos outputs/demos --output outputs/contexts --last 50
PYTHONPATH=src .venv/bin/python scripts/train_waypoint.py --demos outputs/demos --contexts outputs/contexts --output outputs/waypoints --arms current text structured latent --epochs 60
PYTHONPATH=src .venv/bin/python scripts/train_waypoint.py --demos outputs/demos --contexts outputs/contexts --output outputs/subgoal --arms subgoal --epochs 60
PYTHONPATH=src .venv/bin/python scripts/evaluate_policy.py --demos outputs/demos --contexts outputs/contexts --checkpoint outputs/waypoints/latent/best.pt --sim-python /path/to/libero/python --output outputs/eval --execute-steps 1 --stable-checks 10 --release-guard
```

Repeat the evaluation for all interfaces and add `--swap-context` for the informed arms. The task-1 reserve is collected with `--task 1 --split test` over scenes 20 through 23 and combined with `scripts/merge_demos.py`. Raw assets and weights are acquired under their own terms and are excluded from Git.

## Stage 1 evaluation

The [complete results](STAGE1_RESULTS.md) include a rendered subgoal and a separate generated subgoal. The latter uses a second Fast-RUA generation after the verified tool return. The fixed primary matrix was completed before the generated-subgoal comparison was added. Both context families reuse the same expert trajectories. The evaluation includes 20 complete scene pairs per task and family, with a single training seed. Diagnostic repeats are attached only after keys, first actions, steps and outcomes match. The [failure analysis](runs/STAGE1_failure_analysis.json) is post hoc.
