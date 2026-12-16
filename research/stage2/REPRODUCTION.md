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
