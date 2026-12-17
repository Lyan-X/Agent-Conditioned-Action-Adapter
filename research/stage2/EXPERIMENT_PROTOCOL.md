# Stage 2 protocol

Audit recorded manifests, checkpoint hashes, selected token positions, masks, action normalization, scene mappings and reset observations. Use frozen Stage 1 runs without editing their outputs. Distinguish recorded data checks from simulator checks.

For probes split by scene, keeping both targets and context families together. Fit preprocessing on Task 0 training scenes only. Report Task 0 validation and test, Task 1 diagnostic transfer, cross-family transfer and random controls. Labels include relative descriptor and simulator object identity. Report both classes because the relation can change across layouts. Use paired scene bootstrap intervals and preserve counts.

For new experiments register scene IDs, exclusions, seeds, metrics and comparison rules before evaluation. Track physical feasibility separately. Oracle inputs are diagnostic only. Compare the same controller where possible and document changes in training or privileged inputs. Report target selection, approach, lift, transport, release and stable placement separately.

Require genuine tool executions for context. Compare matched relevant changes and semantically verified nuisance variations. Preserve all unsuccessful trials. Use at least three seeds for key methods and aim for at least 30 independent scene pairs per major condition. Record resource use and any shortfall.

## 2026-12-17 · Prospective Stage 2 protocol

Task 0 and Task 1 are diagnostic. Reserve LIBERO-Spatial task IDs 2 and 8, initial states 0–49, before collecting outcomes. Their BDDL definitions contain the two bowls and plate on the table. The task labels remain the controlled near/far assignments used in Stage 1. This tests new layouts under those assignments. It does not evaluate the original LIBERO language goals.

Collect both assignments, retain every expert failure and use complete feasible pairs for policy comparisons. Report the number of exclusions and check image hashes against training scenes. Never use Task 2 or 8 for model selection. If fewer than 30 independent pairs survive, report the shortfall and follow the recorded protocol for any additional tasks.

Train on Task 0 scenes 0–23. Select visual and controller checkpoints using scenes 24–29. Use seeds 7, 19 and 31. Stage 2 context training uses clean, metadata and formatted tool returns. Compare a clean readout with the same readout trained on paired variants and a consistency loss. The visual detector and controller are shared between these readouts. Other perturbation types are reserved for testing.

For each task, report single-episode success, paired success, correct and wrong first lifts, no lift, approach, transport and release after transport. Preserve scene, family and seed identifiers. Bootstrap paired differences by scene and report seed-level results separately. Record resource costs. Use the same controller and release guard for the primary comparison. Run no-guard controls to quantify dependence.

Oracle identity supplies the correct relative descriptor to the visual detector. Oracle pixel supplies projected target and plate centers with a calibrated plane reconstruction. Oracle position supplies their true initial positions to the same learned controller. Oracle waypoint uses the scripted expert phase schedule and true initial positions. This last condition changes the execution rule and is an upper-bound diagnostic. Pixel and position are expected to be nearly equivalent under the fixed camera and planar assumptions.

The visual detector uses privileged training keypoints and the controller uses privileged target and plate positions. Compare the two context readouts against the correct-descriptor control and frozen Stage 1 policies. Report their different supervision and model capacities. Interpret any gain with these differences in mind.

Context replay varies metadata, JSON formatting, paraphrase, irrelevant history, position of irrelevant text, an unrelated tool return and an archived object note. The original tool call is verified and replayed. Added archive calls are scripted and actually dispatched. These tests measure representation sensitivity to controlled replays. They do not establish that the agent would choose the same calls on new prompts. Visual distractors require separate simulator interventions. Record any changed task semantics as a separate condition.


## 2026-12-17 · Closed-loop execution and holdout rules

Verify the seven frozen Stage 1 sidecars against the published export hashes. Record all requested holdout initial states and expert failures. Exclude exact image matches to any Stage 1 diagnostic scene before model evaluation. Report overlap between the two holdout tasks and keep their estimates separate. Only complete expert pairs with complete context pairs enter each comparison. No holdout policy outcome is used to choose a checkpoint or method.

The grounded controller receives a target position and plate position. The context readout affects only a binary near/far choice. For each scene and training seed, simulate both choices and score each trajectory against both intended targets. Reuse a measured trajectory only when the controller inputs and weights are identical. This permits paired nuisance comparisons without rerunning identical actions. Reused outcomes do not increase the number of independent scenes. Validate the materialized results against a direct closed-loop run.

The pretrained text baseline uses the frozen Fast-RUA text backbone with no image input. It pools the last 12 text tokens at layers 8, 16, 24 and 32 and trains the same clean linear readout. It shares the visual detector and controller with the latent readouts. Record the complete text, pooling choice and training seeds. The Stage 1 text policies have different training and capacity and are reported separately.

For each context family, use both target assignments for paired success. Report scene-level paired risk differences, seed-level estimates and crossed bootstrap intervals over seeds and scenes. Compare guard and no-guard with the same checkpoint. The no-guard grounded controller uses a learned gripper output. A scripted expert provides a separate control. Run IDs, raw journals, resource reports and hashes identify the measured trajectories.

The configuration is in `run_matrix.json`. The matrix runner checks idle GPU availability and the project storage budget before each job, logs resource use and supports resuming completed runs. Commands and private server paths remain in local execution records. Public exports contain only run fingerprints, measurements and sanitized resource summaries.


## 2026-12-17 · Tool-span comparison

After observing final-token sensitivity on diagnostic tasks, fix a tool-return-span readout and three ablations before examining independent-task outcomes. The selected span is the first recorded task-tool response, excluding later archive calls. Train with Task 0 scenes 0–23 and seeds 7, 19 and 31. Compare all-layer paired training, all-layer clean-only training, last-layer tool-span paired training and last-layer final-token paired training. Each uses the existing per-seed visual detector and controller.

Measure descriptor decoding and closed-loop paired success for relevant changes and nuisance variants. The selector requires reliable tool-span provenance and does not resolve which response is relevant in an arbitrary multi-tool interaction. Compare with the pretrained text and structured controls. The descriptor is explicit in the tool response.

## 2026-12-17 · Replicated Stage 1 baselines

Train the latent, full-text and structured Stage 1 waypoint policies with seeds 19 and 31 using the original Task 0 training and validation data. The original seed 7 checkpoint and its measured runs remain unchanged. Use the original training recipe, selecting checkpoints by validation loss alone. Evaluate all three arms on Tasks 0, 1, 2 and 8 with the fixed exclusions and shared Release Guard. This extension follows exposure to the earlier holdout results and is a fairness check. It does not make those tasks new holdouts.

The evaluation source uses an unrelated grounded checkpoint for its seed field. The export script verifies the actual Stage 1 checkpoint seed and hash and records both the original field and the corrected seed provenance. Original reports and trajectories are retained. Compare the replicated baselines using scene and training-seed resampling.
