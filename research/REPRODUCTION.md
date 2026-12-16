# Stage 1 reproduction

## Environment and external assets

The recorded model and simulator environments used Python 3.10.16 on Linux. Their observed package versions are in [the model lock](../requirements/agent-py310-linux-cu126.lock) and [the simulator lock](../requirements/simulator-py310-linux.lock). The simulator lock covers the dependency closure of the listed runtime packages. It excludes the separately checked-out LIBERO source. The lock files contain versions, not wheel hashes.

Use separate environments. Install the model lock with PyPI and the [PyTorch CUDA 12.6 index](https://download.pytorch.org/whl/cu126). Install the simulator lock with PyPI and the [PyTorch CUDA 12.1 index](https://download.pytorch.org/whl/cu121). Install the pinned [LIBERO source](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) without replacing the locked dependencies, then configure its asset paths according to upstream instructions. Use a working EGL renderer and ffmpeg for video recording.

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 -r requirements/agent-py310-linux-cu126.lock
python3.10 -m venv .venv-sim
.venv-sim/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cu121 -r requirements/simulator-py310-linux.lock
.venv/bin/python -m pip install -e . --no-deps
.venv/bin/python scripts/fetch_backbone.py --output models/Fast-RUA-4B-SFT
```

The model fetcher checks the pinned weight size and SHA-256. The model, LIBERO assets, and third-party source retain their own terms. They are not distributed here. Configure the simulator's LIBERO import and rendering environment before running the following commands. Check GPU occupancy before every GPU job. Use an idle device and preserve old run directories.

## Collection and training

Use the simulator interpreter for collection and the model interpreter for context extraction and training. The examples use new output directories. Run the GPU-consuming commands through the resource wrapper on an idle device.

```bash
export PYTHONPATH="$PWD/src"
export MUJOCO_GL=egl
SIM="$PWD/.venv-sim/bin/python"
MODEL="$PWD/.venv/bin/python"
BACKBONE="$PWD/models/Fast-RUA-4B-SFT"

"$MODEL" scripts/resource_run.py --gpu 0 --record outputs/demos0.private.json -- "$SIM" scripts/collect_demos.py --task 0 --first 0 --last 50 --output outputs/demos0
"$MODEL" scripts/resource_run.py --gpu 0 --record outputs/demos1a.private.json -- "$SIM" scripts/collect_demos.py --task 1 --first 0 --last 20 --split test --output outputs/demos1a
"$MODEL" scripts/resource_run.py --gpu 0 --record outputs/demos1b.private.json -- "$SIM" scripts/collect_demos.py --task 1 --first 20 --last 24 --split test --output outputs/demos1b
"$MODEL" scripts/merge_demos.py --inputs outputs/demos1a outputs/demos1b --output outputs/demos1

"$MODEL" scripts/resource_run.py --gpu 0 --record outputs/g4.private.json -- \
  "$MODEL" scripts/capture_context.py --model "$BACKBONE" --demos outputs/demos0 --first 0 --last 50 --output outputs/contexts0
"$MODEL" scripts/resource_run.py --gpu 0 --record outputs/g9.private.json -- \
  "$MODEL" scripts/capture_context.py --model "$BACKBONE" --demos outputs/demos1 --first 0 --last 24 --output outputs/contexts1
"$MODEL" scripts/resource_run.py --gpu 0 --record outputs/g10.private.json -- \
  "$MODEL" scripts/capture_invariance.py --model "$BACKBONE" --demos outputs/demos0 --contexts outputs/contexts0 --output outputs/nuisance

"$MODEL" scripts/resource_run.py --gpu 0 --record outputs/g7.private.json -- \
  "$MODEL" scripts/train_waypoint.py --demos outputs/demos0 --contexts outputs/contexts0 --output outputs/waypoints --arms current text structured latent
"$MODEL" scripts/resource_run.py --gpu 0 --record outputs/g7sub.private.json -- \
  "$MODEL" scripts/train_waypoint.py --demos outputs/demos0 --contexts outputs/contexts0 --output outputs/subgoal --arms subgoal
"$MODEL" scripts/resource_run.py --gpu 0 --record outputs/g13.private.json -- \
  "$MODEL" scripts/train_waypoint.py --demos outputs/demos0 --contexts outputs/contexts0 --output outputs/last --arms latent_last
```

The fixed training recipe uses seed 7, 60 epochs, batch size 64 and stride 4. Task 1 has no training examples. Expert demonstrations use privileged object poses. Only the observations, robot state and designated context reach the policies.

## Fixed evaluation

```bash
CHECKPOINTS=(
  current=outputs/waypoints/current/best.pt
  subgoal=outputs/subgoal/subgoal/best.pt
  text=outputs/waypoints/text/best.pt
  structured=outputs/waypoints/structured/best.pt
  latent=outputs/waypoints/latent/best.pt
  latent_last=outputs/last/latent_last/best.pt
)
COMMON=(
  --task0-demos outputs/demos0 --task0-contexts outputs/contexts0
  --task1-demos outputs/demos1 --task1-contexts outputs/contexts1
  --nuisance-contexts outputs/nuisance --checkpoints "${CHECKPOINTS[@]}"
  --sim-python "$SIM" --gpu 0
)
"$MODEL" scripts/run_stage1.py "${COMMON[@]}" --output outputs/primary --video
"$MODEL" scripts/run_stage1_supplement.py   --primary outputs/primary \
  --task0-demos outputs/demos0 --task0-contexts outputs/contexts0 \
  --task1-demos outputs/demos1 --task1-contexts outputs/contexts1 --nuisance-contexts outputs/nuisance   --checkpoints "${CHECKPOINTS[@]}" --sim-python "$SIM" --model "$BACKBONE" \
  --gpu 0 --output outputs/supplement
```

The supplement adds generated subgoals, offline errors, live timing and any missing evaluator-only lift diagnostics. Original outcomes remain primary. A repeated diagnostic is attached only after matching checkpoint, episode keys, first actions, steps and outcomes.

The matrix supports verified completed-job reuse with `--reuse-from` into a new output root. The supplement supports the same option for completed steps with receipts. Interrupted outputs are preserved. Use `--resume` only for an existing run whose completed steps pass verification.

## Public candidate and checks

```bash
"$MODEL" scripts/assemble_stage1.py --primary outputs/primary --supplement outputs/supplement \
  --task0-contexts outputs/contexts0 --task1-contexts outputs/contexts1 --output outputs/public-candidate
```

Review the candidate's sanitized metrics and actual simulator recordings before copying its `runs` and `videos` into `research`. Then run `python scripts/build_stage1_views.py` and the CPU tests. Check the staged diff with `python scripts/check_public.py --staged`. See [the maintenance guide](MAINTENANCE.md) for release and provenance steps.

## Stage 1 public artifacts

The [policy archive](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/download/v0.6-comparison/ACAA-stage1-policies.zip) contains seven sidecars. Verify its SHA-256 against the [policy guide](POLICY_ARTIFACTS.md) before extraction. These are the exported inference policies, not optimizer checkpoints. The evaluation reports retain hashes of the original training checkpoints, and the export manifest connects the two.

The public result views can be rebuilt from the checked-in sanitized reports, figures and video files.

    python scripts/build_stage1_views.py
    python scripts/analyze_stage1_failures.py --help
    python -m unittest discover -s tests -v
    python scripts/check_public.py --tracked

For a new full run, generate the additional subgoal policy and the supplement's generated inputs using the commands recorded by the Stage 1 runner. Preserve the original outputs and use new directories. The supplement evaluates the six original checkpoints and trains the generated-subgoal policy under the same recipe. Its GPU jobs require the same idle-device checks as the primary matrix.

The candidate assembler collects the sanitized run records and actual simulator clips. Build the annotated comparison panels from that candidate with ffmpeg and a local font. Resolve the recorded source hashes against the public Git history. Run the following commands with the specified paths replaced by the new output locations.

    python scripts/build_comparison_video.py --candidate outputs/public-candidate --font /path/to/font.ttf
    python scripts/map_source_revisions.py --runs outputs/public-candidate/runs --output outputs/public-candidate/runs/STAGE1_source_revisions.json

Review the candidate before copying its runs and videos to the public tree. The checked-in [source map](runs/STAGE1_source_revisions.json) marks missing early source hashes explicitly. Video captions are derived from recorded tool results. See [the video index](VIDEOS.md) for the selected scenes and outcomes.

The supplement can be executed after the primary matrix with the six original checkpoints. It generates subgoals, trains the seventh policy, measures live interfaces and evaluates the generated policy. Use the `CHECKPOINTS` array and `BACKBONE` from the fixed-evaluation example above.

    "$MODEL" scripts/run_stage1_supplement.py --primary outputs/primary \
      --task0-demos outputs/demos0 --task0-contexts outputs/contexts0 \
      --task1-demos outputs/demos1 --task1-contexts outputs/contexts1 \
      --nuisance-contexts outputs/nuisance --checkpoints "${CHECKPOINTS[@]}" \
      --sim-python "$SIM" --model "$BACKBONE" --gpu 0 --output outputs/supplement

To reproduce the post hoc first-action analysis from the completed runs, use a new output file.

    "$MODEL" scripts/analyze_stage1_failures.py --primary outputs/primary \
      --supplement outputs/supplement --task0-demos outputs/demos0 \
      --task1-demos outputs/demos1 --include-generated --output outputs/failure-analysis.json

The file checksum manifest covers the frozen Stage 1 evidence. Verify it with `python scripts/verify_checksums.py`. Public release assets have their own hashes in the policy guide.
