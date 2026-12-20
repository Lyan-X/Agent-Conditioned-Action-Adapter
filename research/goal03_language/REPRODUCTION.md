# Goal 03 reproduction

All outputs use new names and refuse to overwrite existing evidence. Run from the independent repository root. The examples use PowerShell on Windows. Keep project, temporary, cache and output paths on D:. Set `$Python` to an existing Python 3.9 interpreter and use a fresh directory for every run.

## Pure checks

~~~powershell
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TEMP = (Join-Path (Get-Location) '.tmp')
$env:TMP = $env:TEMP
& $Python -B -m unittest discover -s tests -p 'test_goal03_*.py' -v
& $Python -B -m acaa_goal03.plan --split validation --audit .tmp/goal03-audit-new.json
& $Python -B -m acaa_goal03.plan --split evaluation_candidate --plan .tmp/goal03-plan-new.jsonl --audit .tmp/goal03-eval-audit-new.json
& $Python -B -m acaa_goal03.summarize_diagnostics --runs research/goal03_language/runs --output .tmp/goal03-diagnostics-new.json
& $Python -B -m acaa_goal03.s2_review research/goal03_language/runs/g03_20261218_172225_s2_extended_pilot.jsonl --output .tmp/goal03-s2-review-new.json
~~~

The plan is symbolic and its candidate IDs are not a sealed split. The review is a post hoc exact-text annotation of the fixed pilot and rejects unseen strings. The summary verifies the scope of the recorded diagnostics.

## CPU physical diagnostics

Use the pinned LIBERO checkout and the separate Python 3.9 environment listed in [cpu_sim_requirements.txt](cpu_sim_requirements.txt). The recorded run used Windows CPU physics without camera rendering. Set pip cache and temporary directories to D: before installing. The requirements include platform-specific packages and are not a Linux OpenVLA environment. On Windows the isolated robosuite installation needed its packaged MuJoCo DLL copied from `mujoco/mujoco.dll` to `robosuite/utils/mujoco.dll`. The DLL SHA-256 was `E7ED69ACCD4D8F51304CA83C70E774A827265F679E878A9B6CA7B5B20E74A023`. In the isolated package only, set `MUJOCO_GPU_RENDERING = False` and `CACHE_NUMBA = False` in `robosuite/macros_private.py`. The scripts disable CUDA and rendering.

Clone the public LIBERO source only into the D: workspace and check out the commit in the model audit. Then generate the candidate files in a new directory. A new registry must match the checked-out source.

~~~powershell
& $Python -B -m venv .tmp/goal03-cpu-new
$Cpu = (Join-Path (Get-Location) '.tmp/goal03-cpu-new/Scripts/python.exe')
$env:PIP_CACHE_DIR = (Join-Path (Get-Location) '.tmp/pip-cache')
& $Cpu -B -m pip install -r research/goal03_language/cpu_sim_requirements.txt
# Apply the isolated DLL and macro setup described above.
& $Cpu -B -m acaa_goal03.libero_cases --source .tmp/libero-upstream --output .tmp/goal03-bddl-new --registry .tmp/goal03-registry-new.json
& $Cpu -B -m acaa_goal03.physics_smoke --libero-source .tmp/libero-upstream --registry .tmp/goal03-registry-new.json --candidate-dir .tmp/goal03-bddl-new --output .tmp/goal03-smoke-new.jsonl --config-dir .tmp/goal03-smoke-config-new
& $Cpu -B -m acaa_goal03.physics_oracle_matrix --libero-source .tmp/libero-upstream --registry .tmp/goal03-registry-new.json --candidate-dir .tmp/goal03-bddl-new --output .tmp/goal03-matrix-new.jsonl --config-dir .tmp/goal03-matrix-config-new
~~~

Use a fresh config directory for each script. The v1–v4 scripts accept the same arguments as the matrix. The matrix uses procedural seeds, privileged object coordinates and a scripted controller. It does not read official initial-state files. The original matrix contains one invalid initial relation, so retain failures and do not treat it as a validated benchmark. The saved relation audit can be repeated with `physics_relation_audit` and the same arguments. The audit fixes task 6 and seed 3300331.

## Official model path

The official OpenVLA model path has not been executed. The bridge requires Linux, the pinned upstream source, the pinned Transformers fork and LIBERO checkout, an isolated compatible environment, the complete locked checkpoint and an authorized project with sufficient space. See [MODEL_AUDIT.md](MODEL_AUDIT.md) and [RESOURCE_AUDIT.md](RESOURCE_AUDIT.md). Do not run until the resource audit passes. The bridge requires the two project roots, current reserved bytes, physical GPU and EGL indices and any reserved GPU UUIDs. The current read-only entry checks the combined 50 GiB project limit, the 50 GiB shared free-space reserve and the GPU mapping. A unique overlay and output must reside inside the authorized project. The overlay links immutable checkpoint files and copies mutable loader files.

The `B0` and `B1` arms use the same checkpoint and official initial states. Run the 10 Spatial tasks with states 0 and 1, then inspect first action chunks and traces. The official source and checkpoint need their own verified dependencies. `--execute` is required. Do not infer runtime parity from unit tests.

For context evaluation, `CAPTURE` requires a registry, generated BDDL directory and a scoped exclusion audit covering stage1, stage2, residual and sealed fingerprints. It opens only the registered development validation layouts. `context_s2` generates G/G+ from the captured images and saves real unedited language and tool traces. Run the S1 replay separately with that manifest and S2 record file. U/F/T/C use the same manifest. A locked evaluation manifest additionally requires matching paired scripted-expert evidence and a complete exclusion audit. No such locked manifest or official physical replay exists yet.

The bridge records action chunks, trace events, token counts, timing and failures. Use `acaa_goal03.statistics --episodes <new-episode-jsonl> --plan <plan-jsonl> --output <new-summary-json>` for paired analysis. Keep online S2 timing separate from replay timing. Treat all planned but unrun cells as missing and retain failed episodes in the appropriate denominators.

To regenerate the separate text-only repair inputs, run

~~~powershell
& $Python -B -m acaa_goal03.language_diagnostics research/goal03_language/runs/g03_20261218_172225_s2_extended_pilot.jsonl --output .tmp/goal03-language-diagnostics-new.json
~~~

These are candidate inputs for a future paired S1 diagnostic. The code only appends a placement sentence when the reviewed target is already correct. It retains the original and never changes the G record.

## Supplied-context diagnostics and videos

The supplied-transcript, retry and plain-text protocols are separate exploratory conditions. Their original outputs and failures are retained. Recompute the plain-text comparison with

~~~powershell
& $Python -B -m acaa_goal03.plain_review --plain research/goal03_language/runs/g03_20261218_s2_supplied_003.jsonl --interactive research/goal03_language/runs/g03_20261218_172225_s2_extended_pilot.jsonl --output .tmp/goal03-plain-audit-new.json
~~~

The offline bundler supports versions 1, 2 and 3 for the corresponding protocols. It emits source only and embeds no private paths. A remote run requires the existing verified checkpoint, four ordered historical images, a checked idle GPU and the authorized interpreter. The program checks the hashes and GPU before model loading. The caller must stream output to a new local file and preserve private preflight logs separately. No server files need be created. See the protocol files for the fixed matrices and constraints.

To recreate the labeled telemetry videos in a new directory, use the isolated CPU environment

~~~powershell
& $Cpu -B scripts/render_goal03_traces.py --input research/goal03_language/runs/g03_20261218_cpu_oracle_matrix_001.jsonl --output-dir .tmp/goal03-traces-new
~~~

The renderer uses recorded samples, not camera frames. It selects the first completed success and first completed failure in source order. It decodes each output to check the frame count and records source and video hashes. Codec versions can change encoded bytes.

## Native initial relations

The audit uses the same procedural states as the CPU matrix and records all native predicate outcomes before and after stabilization. Use a fresh config and output name.

~~~powershell
& $Cpu -B -m acaa_goal03.physics_initial_audit --libero-source .tmp/libero-upstream --registry research/goal03_language/candidate_registry.json --candidate-dir .tmp/goal03_candidate_bddl --reference research/goal03_language/runs/g03_20261218_cpu_oracle_matrix_001.jsonl --output .tmp/goal03-initial-new.jsonl --config-dir .tmp/goal03-initial-config-new
& $Python -B -m acaa_goal03.initial_summary --input .tmp/goal03-initial-new.jsonl --registry research/goal03_language/candidate_registry.json --output .tmp/goal03-initial-summary-new.json
~~~

The runtime guard checks both target objects after stabilization and preserves all other predicate outcomes for review. It cannot establish complete physical feasibility. Locked evaluation still requires paired expert evidence and exclusion fingerprints.


## Cross-skill diagnostics

The CPU validation is a privileged scripted feasibility check. It uses no learned policy or official initial states. Use new paths and the isolated CPU environment described above.

~~~powershell
& $Cpu -B -m acaa_goal03.cross_skill_validate --libero-source .tmp/libero-upstream --candidate-dir .tmp/goal03-bddl-new --config-dir .tmp/goal03-cross-new --output .tmp/goal03-cross-new.jsonl
& $Python -B -m acaa_goal03.cross_skill_report --input .tmp/goal03-cross-new.jsonl --freeze research/goal03_language/CROSS_SKILL_FREEZE.json --output .tmp/goal03-cross-summary-new.json
& $Python -B -m acaa_goal03.skill_structured --output .tmp/goal03-structured-new.json
~~~

The camera capture requires an isolated local OpenGL configuration. It creates three procedural images and records their hashes. Rendering can vary across graphics drivers. The recorded frames are fixed inputs for the visual S2 run.

~~~powershell
& $Cpu -B -m acaa_goal03.skill_capture --libero-source .tmp/libero-upstream --candidate-dir .tmp/goal03-bddl-new --registry research/goal03_language/candidate_registry.json --config-dir .tmp/goal03-camera-config-new --output-dir .tmp/goal03-camera-new
& $Python -B scripts/bundle_goal03_skill.py --output .tmp/goal03-text-bundle-new.b64
& $Python -B scripts/bundle_goal03_skill_image.py --output .tmp/goal03-vision-bundle-new.b64
& $Python -B -m acaa_goal03.skill_s2_image_review --input research/goal03_language/runs/g03_20261218_213550_s2_visual_cross_skill_001.jsonl --text-input research/goal03_language/runs/g03_20261218_211900_s2_cross_skill_002.jsonl --output .tmp/goal03-vision-review-new.json
~~~

The bundles contain source and, for the visual run, the fixed procedural frames. Use the authorized server interpreter with Python bytecode disabled. Stream the one-line bundle to the interpreter over SSH, decode it in memory and pass the required model, project roots, reservation and verified physical GPU and EGL indices. Use a fresh local output name. The scripts check storage, model identity and GPU mapping before loading. No server deployment is required. Keep any private preflight logs outside the public artifact set.

The manual reviews are tied to exact recorded source bytes. Their labels are post hoc and should not be interpreted as closed-loop success. See [the S2 diagnostic report](CROSS_SKILL_S2_REPORT.md).

## OpenVLA-OFT CPU audit

See [the CPU audit](OFT_CPU_AUDIT.md) for the isolated environment, locked downloads and commands. These checks do not run the full 7B backbone or a robot rollout.

## S2 tool-ID remapping

See [the fixed-scene pilot](S2_ID_GRID_REPORT.md) for source verification, the SSH launcher and offline review commands.

## Format guidance, scene templates and procedural loop

Use fresh D: paths and the isolated environments described above. The format launcher performs a storage and GPU preflight and refuses to proceed if the budget guard fails.

~~~powershell
& $Python -B scripts/run_goal03_s2_format_grid.py --check-only
& $Python -B -m acaa_goal03.skill_s2_format_review --baseline research/goal03_language/runs/g03_20261218_230200_s2_id_grid_001.jsonl --format research/goal03_language/runs/g03_20261218_232408_s2_format_grid_repeat.jsonl --protocol research/goal03_language/S2_FORMAT_GRID_PROTOCOL.json --output .tmp/goal03-format-review-new.json
& $Python -B -m acaa_goal03.skill_s2_format_semantics --baseline research/goal03_language/runs/g03_20261218_230200_s2_id_grid_001.jsonl --format research/goal03_language/runs/g03_20261218_232408_s2_format_grid_repeat.jsonl --protocol research/goal03_language/S2_FORMAT_GRID_PROTOCOL.json --output .tmp/goal03-format-semantics-new.json
~~~

The [integration and scene audit](INTEGRATION_AND_SCENE_AUDIT.md) gives commands for the public BDDL comparison and procedural loop check. No official held-out states are required.

## Standard S2 and symbolic context audit

Use the D: isolated environment and fresh output paths. The S2 launchers check pinned sources, capture hashes, the project budget and physical GPU/EGL mapping. Execution requires the authorized server arguments and an idle GPU. Do not reuse a run name. Private preflight logs stay outside the public artifact set.

~~~powershell
& $Python -B scripts/run_goal03_standard_s2.py --check-only
& $Python -B scripts/run_goal03_standard_s2_plus.py --check-only
& $Python -B -m acaa_goal03.context_suite --output .tmp/context-suite-new.json
& $Python -B -m acaa_goal03.paired_power --output .tmp/paired-power-new.json
& $Python -B -m acaa_goal03.skill_tool_audit --data-dir research/goal03_language --output .tmp/tool-audit-new.json
& $Python -B -m acaa_goal03.skill_s2_joint --audit research/goal03_language/S2_TOOL_TRACE_AUDIT.json --output .tmp/joint-new.json
& $Python -B -m acaa_goal03.standard_s2_pair --g research/goal03_language/runs/g03_20261219_standard_s2_g_001.jsonl --gplus research/goal03_language/runs/g03_20261219_standard_s2_gplus_001.jsonl --capture research/goal03_language/figures/standard_capture_001/capture.json --g-review research/goal03_language/STANDARD_S2_REVIEW.json --gplus-review research/goal03_language/STANDARD_S2_PLUS_REVIEW.json --output .tmp/standard-pair-new.json
~~~

The CPU capture and replay require the pinned LIBERO checkout and isolated simulator site. Their entry points are `acaa_goal03.standard_capture` and `acaa_goal03.standard_capture_check`. Both require `--execute` and fresh configuration paths. The replay also requires the capture manifest and a fresh JSONL output.

The full S1 replay requires authorized checkpoint deployment, available disk and a verified idle GPU. Its entry point is `acaa_goal03.standard_replay`. It fails on a mismatched stabilized RGB frame. Rendering differences across hosts may require a separately recorded same-host capture and new S2 generation. No real S1 run has been performed.

## Symbolic S2 and deterministic text

~~~powershell
& $Python -B scripts/run_goal03_context_suite_s2.py --check-only
& $Python -B -m acaa_goal03.context_suite_text --output .tmp/context-t-new.json
& $Python -B -m acaa_goal03.context_suite_s2_review --raw research/goal03_language/runs/g03_20261219_context_suite_s2_001.jsonl --review research/goal03_language/CONTEXT_S2_REVIEW.json --output .tmp/context-s2-review-new.json
~~~

The S2 launcher uses the same authorized single-GPU preflight as the standard language launcher. The [protocol](CONTEXT_S2_PROTOCOL.json) fixes source hashes, seed, model and stopping rules. The [report](CONTEXT_S2_REPORT.md) defines the review criteria and limits.

## Privileged process feasibility

Use the isolated CPU simulator and fresh output and configuration paths. The three probe modules verify their source and registry hashes before execution.

~~~powershell
& $Cpu -B -m acaa_goal03.physics_context_probe --libero-source .tmp/libero-upstream --candidate-dir .tmp/goal03_candidate_bddl --config-dir .tmp/process-new-config --registry research/goal03_language/candidate_registry.json --output .tmp/process-new.jsonl --execute
& $Cpu -B -m acaa_goal03.physics_context_probe_v2 --libero-source .tmp/libero-upstream --candidate-dir .tmp/goal03_candidate_bddl --config-dir .tmp/process-diag-new-config --registry research/goal03_language/candidate_registry.json --output .tmp/process-diag-new.jsonl --execute
& $Cpu -B -m acaa_goal03.physics_context_probe_v3 --libero-source .tmp/libero-upstream --candidate-dir .tmp/goal03_candidate_bddl --config-dir .tmp/process-v3-new-config --registry research/goal03_language/candidate_registry.json --output .tmp/process-v3-new.jsonl --execute
& $Cpu -B -m acaa_goal03.physics_context_compare --baseline research/goal03_language/runs/g03_20261219_physical_process_001.jsonl --diagnostic research/goal03_language/runs/g03_20261219_physical_process_diag_002.jsonl --intervention research/goal03_language/runs/g03_20261219_physical_process_v3_001.jsonl --output .tmp/process-comparison-new.json
~~~

## Paired context, language controls and state videos

All commands use new output names. Set the existing Python and simulator interpreter variables as described above. The capture uses local OpenGL for RGB, and the video replays use CPU state drawings. Do not open official initialization files.

~~~powershell
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TEMP = (Join-Path (Get-Location) '.tmp')
$env:TMP = $env:TEMP
& $Cpu -B -m acaa_goal03.paired_context_capture --libero-source .tmp/libero-upstream --candidate-dir .tmp/goal03_candidate_bddl --config-dir .tmp/paired-capture-new-config --output-dir .tmp/paired-capture-new --execute
& $Cpu -B -m acaa_goal03.paired_context_physics --libero-source .tmp/libero-upstream --candidate-dir .tmp/goal03_candidate_bddl --config-dir .tmp/paired-physics-new-config --capture-dir .tmp/paired-capture-new --output .tmp/paired-physics-new.jsonl --execute
& $Python -B -m acaa_goal03.skill_language_baselines --output .tmp/paired-language-new.json
& $Cpu -B -m acaa_goal03.privileged_video_replay --libero-source .tmp/libero-upstream --candidate-dir .tmp/goal03_candidate_bddl --config-dir .tmp/paired-video-new-config --capture-dir research/goal03_language/figures/paired_context_capture_001 --output-dir .tmp/paired-video-new --execute
& $Cpu -B -m acaa_goal03.privileged_video_report --directory .tmp/paired-video-new --physical research/goal03_language/runs/g03_20261219_paired_context_physics_001.jsonl --output .tmp/paired-video-audit-new.json
~~~

The S2 bundlers verify the recorded capture and source hashes. Replay S2 using the authorized server and the single-GPU preflight procedure above. The complete-instruction protocol pins the original capture and short-condition output. Re-rendered images can differ across drivers and cannot replace those fixed inputs.

~~~powershell
& $Python -B scripts/bundle_goal03_paired_context.py --capture research/goal03_language/figures/paired_context_capture_001 --output .tmp/paired-context-new.b64
& $Python -B scripts/bundle_goal03_sufficient.py --capture research/goal03_language/figures/paired_context_capture_001 --output .tmp/sufficient-context-new.b64
& $Python -B -m acaa_goal03.paired_context_report --capture research/goal03_language/figures/paired_context_capture_001 --physical research/goal03_language/runs/g03_20261219_paired_context_physics_001.jsonl --s2 research/goal03_language/runs/g03_20261219_paired_context_s2_001.jsonl --labels research/goal03_language/PAIRED_CONTEXT_SEMANTICS.json --output .tmp/paired-results-new.json
& $Python -B -m acaa_goal03.paired_context_failure_audit --s2 research/goal03_language/runs/g03_20261219_paired_context_s2_001.jsonl --labels research/goal03_language/PAIRED_CONTEXT_SEMANTICS.json --output .tmp/paired-failures-new.json
& $Python -B -m acaa_goal03.sufficient_context_report --original research/goal03_language/runs/g03_20261219_paired_context_s2_001.jsonl --sufficient research/goal03_language/runs/g03_20261219_sufficient_context_s2_001.jsonl --original-labels research/goal03_language/PAIRED_CONTEXT_SEMANTICS.json --labels research/goal03_language/SUFFICIENT_CONTEXT_SEMANTICS.json --output .tmp/sufficient-results-new.json
~~~

The manual labels are bound to the exact recorded S2 bytes. New generations require new review. None of these commands runs the 7B policy.

## OpenPI fallback metadata audit

With the project Python path configured, compare the public object metadata or inspect an authorized local root using the [read-only audit](OPENPI_FALLBACK_AUDIT.md). No model data is downloaded by this command.

~~~text
python -B -m acaa_goal03.openpi_checkpoint_audit --lock research/goal03_language/openpi_pi05_libero_lock.json --check-upstream
~~~

## Additional diagnostics and byte verification

See [the supplemental report](ADDITIONAL_DIAGNOSTICS.md) for evidence and commands. Verify Git object hashes with `python -B scripts/verify_goal03_evidence_bytes.py --revision HEAD`. Explicit Git attributes preserve the bytes used in the original evidence hashes.

## Procedural language and geometry diagnostics

The executed protocol snapshots retain the exact Windows line endings used by the runs. The corresponding preregistered JSON files have identical parsed content. Use the executed snapshots when verifying raw protocol hashes.

~~~text
python -B scripts/verify_goal03_procedural_evidence.py --revision HEAD
python -B scripts/analyze_goal03_procedural_language.py --run <recorded-jsonl> --protocol research/goal03_language/PROCEDURAL_LANGUAGE_DIAG_EXECUTED_PROTOCOL.json --output <fresh-output.json>
python -B scripts/verify_goal03_procedural_semantics.py --run <recorded-jsonl> --review research/goal03_language/PROCEDURAL_LANGUAGE_REVIEW.json --output <fresh-review.json>
~~~

The original paired procedural S2 run was gated off after task 6 failed. The separate language-only diagnostic used all four retained images. Its launcher requires the authorized server, dedicated Python, existing model and project paths, a fresh run ID and output paths. The GPU and shared-storage checks run immediately before loading. Use one idle 4090 and preserve prior runs. The geometry and region-intervention modules require the pinned local LIBERO and OFT source, the retained capture and fresh D: configuration/output paths. Their protocols and executed results specify the inputs. They run without CUDA. The intervention changes only in-memory simulator state.

## Guarded pretrained entry

Use `python -B -m acaa_goal03.verified_openvla_readonly` for a new pretrained run. Set `ACAA_PERSONAL_ROOT` to the authorized personal directory under the shared data filesystem. The entry checks the selected GPU before launch and installs the current storage guard in the actual bridge. Supply the pinned sources, verified checkpoint and lock, fresh project-local overlay and output, both project roots, reservation, GPU and EGL indices, arm and `--execute`. Locked context evaluations also require exclusion provenance. The bridge-only entry does not install the read-only checkpoint loader.

## Unguided submission comparison

From the repository root, set `PYTHONPATH=src` and run

~~~text
python -B -m acaa_goal03.unguided_submission_report --verify research/goal03_language/S2_UNGUIDED_SUBMISSION_RESULTS_002.json
~~~

For a fresh derived file use `--output <new-path>`. The command does not run a model or write to the server. See the [report](S2_UNGUIDED_SUBMISSION_REPORT.md) for scope and limitations.
