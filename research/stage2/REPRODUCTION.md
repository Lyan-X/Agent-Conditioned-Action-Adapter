# Stage 2 reproduction

The matrix uses the frozen Stage 1 sidecars, existing Fast-RUA weights and a local LIBERO installation. The project does not redistribute third-party model weights, simulator assets or demonstrations. The relative paths in `run_matrix.json` identify the study's original artifacts. Update a copy of the configuration to point to your own installations.

Check the public Stage 1 sidecar hashes first.

```bash
python scripts/stage2_checkpoint_audit.py \
  --manifest research/runs/STAGE1_policy_exports.json \
  --sidecars "$SIDECARS" --output "$CHECKPOINT_AUDIT"
```

Collect expert demonstrations and actual tool interactions using `collect_demos.py` and `capture_context.py`. The holdouts use tasks 2 and 8 and initial states 0–49. Run the holdout audit before evaluating any policy on them.

```bash
python scripts/stage2_holdout_audit.py \
  --diagnostic-demos "$TASK0_DEMOS" "$TASK1_DEMOS" \
  --holdout "t2=$TASK2_DEMOS,$TASK2_CONTEXTS" "t8=$TASK8_DEMOS,$TASK8_CONTEXTS" \
  --output "$HOLDOUT_AUDIT"
```

The matrix runner checks GPU occupancy and the project storage budget before each job. Select a GPU permitted by your own environment. The commands below use the study's phase order.

```bash
python scripts/stage2_run_matrix.py --config "$CONFIG" --phase oracle \
  --tasks 0 1 --audit "$HOLDOUT_AUDIT" --sim-python "$SIM_PYTHON" \
  --gpu "$GPU" --output "$ORACLE_RUNS"
python scripts/stage2_run_matrix.py --config "$CONFIG" --phase grounded \
  --tasks 0 1 2 8 --audit "$HOLDOUT_AUDIT" --sim-python "$SIM_PYTHON" \
  --gpu "$GPU" --output "$GROUNDED_RUNS"
python scripts/stage2_run_matrix.py --config "$CONFIG" --phase noguard \
  --tasks 0 1 --audit "$HOLDOUT_AUDIT" --sim-python "$SIM_PYTHON" \
  --gpu "$GPU" --output "$NOGUARD_RUNS"
```

Use `--resume` with the same arguments to continue a checked matrix. Preserve partial journals and inspect any mismatch before resuming. The baseline phase requires generated subgoals captured with `capture_subgoals.py`.

```bash
python scripts/stage2_run_matrix.py --config "$CONFIG" --phase baselines \
  --tasks 0 1 2 8 --audit "$HOLDOUT_AUDIT" --sim-python "$SIM_PYTHON" \
  --gpu "$GPU" --output "$BASELINE_RUNS"
```

For a given seed, `stage2_grounded_rollouts.py` measures both possible target choices. `stage2_materialize.py` scores those trajectories for each context and the actual intended target. Use `stage2_verify_reuse.py` with a direct run to check the equivalence. The materialized conditions share trajectories and cannot be counted as independent experiments.

Export completed runs with `stage2_export_runs.py` and calculate the paired statistics with `stage2_summarize_export.py`. The export includes per-assignment outcomes, available failure traces, run fingerprints and sanitized resource reports. Context replay changes only the recorded input and retains the original scene. Visual distractors and spatial interventions use separately reconstructed simulator scenes.


## 2026-12-17 · Auxiliary controls and tool-span readout

After the grounded matrix, run the anchored comparison using the fixed readouts trained on Task 0 only. The tool-span selector requires the recorded first task-tool response span. The clean-only and last-layer variants are ablations. The last-layer final-token variant controls the choice of span with layer count matched.

```bash
export PYTHONPATH=src:scripts PYTHONDONTWRITEBYTECODE=1
python scripts/stage2_anchored.py train \
  --contexts outputs/G4_20261216_002 \
  --augmented outputs/stage2_context_train_001/metadata outputs/stage2_context_train_001/format \
  --output outputs/stage2_anchored_train_001
python scripts/stage2_anchored_probe.py \
  --task 0=outputs/G4_20261216_002,outputs/stage2_context_test_t0_001 \
         1=outputs/G9_20261216_001,outputs/stage2_context_test_t1_001 \
  --anchored outputs/stage2_anchored_train_001 --grounded outputs/stage2_train_grounded_001 \
  --output outputs/stage2_anchored_probe_001.json
```

The auxiliary runner executes the fixed anchored materialization, pretrained text baseline, actual generated subgoals, spatial interventions and simulation videos. It checks the idle GPU and storage budget per job. It fingerprints completed outputs and preserves partial outputs for inspection. Supply the local model directory and simulator interpreter. Run the generated phase before the main baseline matrix and the anchored and text phases after the grounded matrix.

```bash
python scripts/stage2_auxiliary.py --phase generated --config research/stage2/run_matrix.json \
  --model "$MODEL_DIR" --sim-python "$SIM_PY" --gpu "$GPU_INDEX"
python scripts/stage2_auxiliary.py --phase text --config research/stage2/run_matrix.json \
  --model "$MODEL_DIR" --sim-python "$SIM_PY" --gpu "$GPU_INDEX"
python scripts/stage2_auxiliary.py --phase anchored --config research/stage2/run_matrix.json \
  --model "$MODEL_DIR" --sim-python "$SIM_PY" --gpu "$GPU_INDEX"
python scripts/stage2_auxiliary.py --phase noguard --config research/stage2/run_matrix.json \
  --model "$MODEL_DIR" --sim-python "$SIM_PY" --gpu "$GPU_INDEX"
python scripts/stage2_auxiliary.py --phase spatial --config research/stage2/run_matrix.json \
  --model "$MODEL_DIR" --sim-python "$SIM_PY" --gpu "$GPU_INDEX"
python scripts/stage2_auxiliary.py --phase video --config research/stage2/run_matrix.json \
  --model "$MODEL_DIR" --sim-python "$SIM_PY" --gpu "$GPU_INDEX"
```

Run the main baseline matrix after generated contexts exist. The text-only encoder uses no images. All candidate and text readouts share the per-seed visual detector and controller. Reused binary-choice trajectories do not add independent observations. Export completed runs with `stage2_export_runs.py`, then run `stage2_summarize_export.py` for raw counts, crossed intervals and matched differences.

The no-guard phase extends the Task 0 and Task 1 grounded controller comparison to seeds 19 and 31 after the main no-guard seed 7 runs. It reuses each physical trajectory for the fixed context readouts.

Generate the paper tables and figures from the completed public summary and training report with the optional Matplotlib dependency.

```bash
python scripts/stage2_render_results.py \
  --summary research/stage2/runs/stage2_closed_loop_summary_001.json \
  --training research/stage2/runs/stage2_train_grounded_001.json \
  --tables outputs/stage2_render_new.tex --figure-dir outputs/stage2_render_new_figures
```


## 2026-12-17 · Relative controller protocol

Train the relative controller on the same Task 0 expert trajectories and validation split as the grounded controller. The combined checkpoint includes the frozen per-seed visual detector and tool-span readout. The report records the input checkpoint hashes and validation curves. No third-party model weights are included.

```bash
python scripts/stage2_relative_control.py train \
  --demos "$TASK0_DEMOS" --scene-report "$TASK0_SCENE_REPORT" --calibration "$CALIBRATION" \
  --contexts "$TASK0_CONTEXTS" --augmented "$METADATA_CONTEXTS" "$FORMAT_CONTEXTS" \
  --grounded "$GROUNDED_CHECKPOINTS" --anchored "$ANCHORED_CHECKPOINTS" \
  --output "$RELATIVE_CHECKPOINTS"
python scripts/stage2_auxiliary.py --phase relative_diagnostic --config research/stage2/run_matrix.json \
  --model "$MODEL_DIR" --sim-python "$SIM_PY" --gpu "$GPU_INDEX"
python scripts/stage2_auxiliary.py --phase relative_holdout --config research/stage2/run_matrix.json \
  --audit "$HOLDOUT_AUDIT" --model "$MODEL_DIR" --sim-python "$SIM_PY" --gpu "$GPU_INDEX"
```

The diagnostic phase compares the relative controller and the original controller using true positions, alongside the fixed anchored readout. The holdout phase uses the preregistered scene exclusions. The relative context evaluation reuses physical binary-choice trajectories, with the same scoring rule as the grounded experiment.


## Trace archive

The diagnostic trace archive is gzip-compressed JSONL. Its decompressed SHA-256 matches `traces_sha256` in the [diagnostic index](runs/stage2_execution_diagnostic_index_001.json). Each line identifies the run and contains measured simulation states, actions and predicted waypoints. The [trace summary](runs/stage2_execution_trace_summary_001.json) is produced by `stage2_analyze_traces.py` from the uncompressed export. These categories describe observed stages and do not by themselves identify a cause.

For a conditional interval at a single trained seed, the final summary reports a Wilson interval over scene pairs. Crossed bootstrap intervals resample training seeds and scenes. An empirical bootstrap can give a degenerate interval when every observed pair has the same outcome. Three seeds and the fixed scene selection limit inference.

## 2026-12-17 · Relative controller diagnostic

After the fixed grounded and tool-span training and materialization, run the relative diagnostic and then the independent-task phase. The diagnostic results must be recorded before starting the holdout phase. The latter requires the frozen holdout audit. The diagnostic export uses the per-seed materializations, the original oracle runs and the relative oracle runs. The full matrix is collected with `scripts/stage2_finalize_export.py` once all documented phases are complete.

```bash
python scripts/stage2_auxiliary.py --phase relative_diagnostic --config "$CONFIG" --model "$MODEL_DIR" --sim-python "$SIM_PY" --gpu "$GPU_INDEX"
python scripts/stage2_auxiliary.py --phase relative_holdout --config "$CONFIG" --audit "$HOLDOUT_AUDIT" --model "$MODEL_DIR" --sim-python "$SIM_PY" --gpu "$GPU_INDEX"
```

## 2026-12-17 · Initial action and waypoint analysis

Run `scripts/stage2_action_consistency.py` with the recorded Task 0 and Task 1 demos, clean contexts, variant roots and scene-label reports. Supply the grounded, anchored, relative and frozen Stage 1 checkpoints. The script uses one CPU thread and records wall and process CPU time. Its output is checked against materialized closed-loop first actions by `scripts/stage2_verify_action_consistency.py`. The output is a fixed-observation analysis and adds no independent simulation trials.

## Replicated Stage 1 baseline policies

The original Stage 1 latent, text and structured policies are frozen at seed 7. The additional seeds 19 and 31 use the original Task 0 demonstration and context manifests, 60 epochs, batch size 64, stride 4 and learning rate 0.0003. This fairness check was added after observing the Stage 2 holdout results. Training and checkpoint selection use only the original training and validation splits.

The runner checks available GPU and project storage before each job. Use the same configuration and holdout audit as the matrix. The collect phase checks the checkpoint seed and hash, preserves the original outputs and normalizes the exported seed field.

~~~bash
python scripts/stage2_replicate_stage1.py --config "$CONFIG" \
  --audit "$HOLDOUT_AUDIT" --sim-python "$SIM_PY" --gpu "$GPU_INDEX"
python scripts/stage2_replicate_stage1.py --config "$CONFIG" \
  --audit "$HOLDOUT_AUDIT" --sim-python "$SIM_PY" --gpu "$GPU_INDEX" --phase collect
~~~

Use `--resume` on the run phase after inspecting any partial output. A completed report with a changed hash or an unjournaled output stops the runner. The original simulation results remain in place.

## Final export and verification

The export requires the fixed output directory names used by the documented matrix and auxiliary phases. It rejects missing completed runs. The record and trace hashes in the index refer to the uncompressed files.

~~~bash
python scripts/stage2_finalize_export.py --root outputs \
  --output outputs/stage2_final_export_001 --resources outputs/stage2_final_resources_001.json
python scripts/stage2_summarize_export.py --export outputs/stage2_final_export_001 \
  --output outputs/stage2_final_summary_001.json
python scripts/stage2_analyze_traces.py --export outputs/stage2_final_export_001 \
  --output outputs/stage2_final_trace_summary_001.json
python scripts/stage2_swap_analysis.py \
  --normal research/runs/STAGE1_G14_t1_latent_rollouts.json \
  --swapped research/runs/STAGE1_G15_t1_latent_swap_rollouts.json \
  --output outputs/stage2_swap_analysis_001.json
~~~

To inspect the published compressed traces, decompress into a new file named `traces.jsonl` beside the published index and records. Verify its SHA-256 against `traces_sha256` before running the trace analysis. The summary uses 5,000 crossed scene and seed bootstrap draws. A boundary interval can be degenerate when all observations agree. Single-seed Wilson intervals describe the conditional scene-pair uncertainty.

The [policy artifact guide](POLICY_ARTIFACTS.md) covers project-trained checkpoint exports. Actual simulator rollouts and feature extraction require the separately licensed local dependencies and frozen agent. The published records support analysis without a GPU.

## Published export audit

From the repository root, verify the published matrix without running a simulator.

~~~bash
python scripts/stage2_audit_export.py \
  --index research/stage2/runs/stage2_closed_loop_index_001.json \
  --records research/stage2/runs/stage2_closed_loop_records_001.jsonl \
  --traces research/stage2/runs/stage2_closed_loop_traces_001.jsonl.gz \
  --resources research/stage2/runs/stage2_closed_loop_resources_001.json \
  --output outputs/stage2_export_audit_new.json
~~~

The published [audit](runs/stage2_closed_loop_audit_001.json) distinguishes direct rollouts, physical choice rollouts, reused assignment scores and duplicate source records. These categories are not independent samples. The gzip trace file can be decompressed to a new file and checked against the index before rerunning trace analysis.

The spatial displacement analysis uses matched physical targets and the exported scene-level predictions. See [spatial grounding](SPATIAL_GROUNDING.md) for its scope and the command in that document.
