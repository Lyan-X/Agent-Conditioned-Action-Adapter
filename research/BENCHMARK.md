# Paired LIBERO benchmark

## Scope

The first benchmark uses LIBERO-Spatial task 0 and two black bowls with the same plate destination. Each scene is run with two target assignments. The current image, robot state, instruction and physics are identical within a pair.

The tool family asks the agent to look up the current order in a controlled assignment registry. The history family starts with an earlier request to inspect one bowl. The agent executes the inspection tool and receives a result before the fixed current instruction asks it to move the previously inspected bowl. The inspection tool checks the scene catalog and associated image. These are controlled simulator tools and histories.

## Data and splits

G3_20261216_002 collected 100 successful scripted expert trajectories from 50 initial states. The expert uses simulator object poses and a Cartesian servo. The evaluated policies receive only RGB, proprioception and the selected context. The policy state adds the previous gripper command and its duration to the nine observed pose and gripper values.

The fixed split has 24 training scenes, six validation scenes and 20 test scenes. Each scene has two targets and both context families. G4_20261216_002 executed 200 tool calls and captured post-return states with zero failures. Each family has 20 held-out scene pairs. The same demonstrations are reused across the two context formulations.

The [public summary](runs/G3_G4_20261216_summary.json) records manifest hashes, initial-image hashes, state agreement and expert errors. It contains no raw simulator assets or model weights. Initial states are held out, while the underlying task and scene family are shared across splits. Generalization to a new task family remains untested.

## Interface and evaluation

The adapter predicts eight seven-dimensional normalized OSC actions. The controller runs at 20 Hz. Policy input uses the current 64 × 64 RGB view, proprioception and context from the initial agent handoff. The agent is not rerun at every control step.

Compare current-only, full text, structured descriptor and latent states using the same expert trajectories and scene splits. The latent arm selects layers 8, 16, 24 and 32 over tool-return and final prompt positions. Full text includes the recorded call and return in order. The structured field comes from the actual tool return.

Success requires the assigned bowl to finish within 0.06 metres horizontally of the plate centre, with a height difference between −0.01 and 0.10 metres. The closed-loop evaluator also requires an open gripper command. A pair succeeds when both target assignments succeed. Swapped context tests whether the action changes with the evidence.

## Reproduction

Use a configured LIBERO runtime with the task assets and the pinned Fast-RUA checkpoint. The LIBERO Python source matched [upstream revision 8f1084e3132a39270c3a13ebe37270a43ece2a01](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01). The tested environment used robosuite 1.4.1, MuJoCo 3.3.0 and NumPy 1.26.4.

The task BDDL SHA-256 is `9b59eb1287802868ad9bc78d58e6d36d4ba31134e679cfdbdf4b0feb660c959b`. The initial-state file SHA-256 is `cbbc73792ce546c9bec181fd328a411d3183074840b282671dee481511381d0a`. The external asset files are not distributed here.

Run the simulator commands with the configured LIBERO interpreter and the model commands with the isolated model environment. Select a checked idle GPU for each job. Use new output directories.

```bash
python scripts/collect_demos.py --output outputs/demos --first 0 --last 50
.venv/bin/python scripts/capture_context.py --model models/Fast-RUA-4B-SFT --demos outputs/demos --output outputs/contexts --last 50
PYTHONPATH=src .venv/bin/python scripts/train_policy.py --demos outputs/demos --contexts outputs/contexts --output outputs/training --epochs 60
PYTHONPATH=src .venv/bin/python scripts/evaluate_policy.py --demos outputs/demos --contexts outputs/contexts --checkpoint outputs/training/latent/best.pt --sim-python /path/to/libero/python --output outputs/eval-latent
```

Repeat evaluation for each arm and with `--swap-context` for the informed arms. The simulator subprocess must inherit the LIBERO configuration and import path. Runtime setup and output artifacts remain local.

## Limits

The task is a controlled interface experiment with a single scene family and scripted privileged demonstrations. It does not establish general robot autonomy. Model tool calls are explicitly requested in the task prompt. The benchmark does not yet evaluate a generated-subgoal baseline or a native trajectory route.
