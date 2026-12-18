# OpenVLA-OFT CPU integration audit

This audit verifies parts of the official joint checkpoint and the integration code. The full 7B backbone was not loaded. No OpenVLA robot rollout or performance estimate was produced.

## Evidence

| Check | Observation | Scope |
|---|---|---|
| Official processor | 40 official task prompts, 96 symbolic U/F/T/C prompts, 44 nonempty historical G/G+ outputs | 180 processor calls on CPU. Four historical outputs had no text and were retained as skipped. |
| Prompt wrapper | 40/40 raw and wrapped processor outputs matched | Token IDs, attention masks and image tensors. Three unrelated procedural image fixtures were reused. |
| Token length | Maximum 136 tokens, below the 2048-token model limit | Does not establish language sufficiency. |
| Official action head | Strictly loaded the 300000 checkpoint, 151,117,831 parameters | Synthetic BF16 hidden states [1,56,4096] produced finite [1,8,7] output with an exact repeat. |
| Official proprio projector | Strictly loaded the 300000 checkpoint, 16,818,176 parameters | Synthetic [1,8] input produced finite [1,4096] output. |
| Statistics | Checked all four LIBERO suites | Upstream proprio normalization and action unnormalization matched the independently calculated formulas, including the action mask. |
| Synthetic integration | Unmodified upstream fusion and action code with two tiny randomly initialized vision backbones and a two-layer, 64-dimensional random Llama | Two synthetic views and synthetic proprio produced finite [8,7] actions. Raw and wrapped calls matched. Center crop was disabled. |

The synthetic model is untrained and does not measure official policy quality. The trained head and projector were tested separately with synthetic inputs. The CPU processor audit does not exercise the upstream TensorFlow crop or genuine paired wrist images. Neither test establishes B0/B1 closed-loop equivalence.

Evidence files are [processor audit](OFT_PROCESSOR_AUDIT.json), [processor records](runs/g03_20261218_oft_processor_audit_001.jsonl), [component audit](OFT_COMPONENT_AUDIT.json) and [synthetic integration](OFT_SYNTHETIC_INTEGRATION.json).

## Provenance

The [joint checkpoint](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10/tree/638918f3d1c2e43a39a8a20772bdb8b91835e4b7) is pinned by revision. The two component files are verified against the [model lock](openvla_model_lock.json) before loading with PyTorch's weights-only mode. Official upstream source is pinned to [e4287e9](https://github.com/moojink/openvla-oft/tree/e4287e94541f459edc4feabc4e181f537cd569a8). The audit verifies the relevant source files against the Git objects. The isolated Transformers fork is pinned to commit bc339d9ad707454c0c115970db43c260067c61ab. No model weight files are committed.

## Reproduction

Use a new D: workspace cache and output names. The commands assume the pinned upstream and LIBERO checkouts and the procedural camera capture have been prepared as described in [REPRODUCTION.md](REPRODUCTION.md). The package lock records the Windows CPU environment used for these checks. It is separate from the Linux GPU evaluation environment.

~~~powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
$env:TEMP = Join-Path (Get-Location) '.tmp'
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path (Get-Location) '.tmp/pip-cache'
$env:PIP_CONFIG_FILE = 'NUL'
$env:PYTHONNOUSERSITE = '1'
& $Python -B -m venv .tmp/goal03-oft-cpu-new
$OftCpu = Join-Path (Get-Location) '.tmp/goal03-oft-cpu-new/Scripts/python.exe'
& $OftCpu -B -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch==2.2.0+cpu' 'torchvision==0.17.0+cpu'
& $OftCpu -B -m pip install --no-cache-dir -r requirements/oft_cpu_audit.txt
& $OftCpu -B -m pip check
& $OftCpu -B -m acaa_goal03.oft_assets --lock research/goal03_language/openvla_model_lock.json --output-dir .tmp/goal03-oft-assets-new
& $OftCpu -B -m acaa_goal03.oft_components --lock research/goal03_language/openvla_model_lock.json --output-dir .tmp/goal03-oft-components-new
& $OftCpu -B -m acaa_goal03.oft_preprocess --assets .tmp/goal03-oft-assets-new --lock research/goal03_language/openvla_model_lock.json --upstream .tmp/openvla-oft-upstream --libero .tmp/libero-upstream --images .tmp/goal03-vision-capture-001 --s2-records research/goal03_language/runs/g03_20261218_172225_s2_extended_pilot.jsonl --cache-dir .tmp/goal03-oft-process-new --output .tmp/goal03-oft-process-new.jsonl --summary .tmp/goal03-oft-process-summary-new.json
& $OftCpu -B -m acaa_goal03.oft_component_audit --upstream .tmp/openvla-oft-upstream --components .tmp/goal03-oft-components-new --assets .tmp/goal03-oft-assets-new --lock research/goal03_language/openvla_model_lock.json --output .tmp/goal03-oft-component-new.json
& $OftCpu -B -m acaa_goal03.oft_synthetic_integration --upstream .tmp/openvla-oft-upstream --assets .tmp/goal03-oft-assets-new --lock research/goal03_language/openvla_model_lock.json --cache .tmp/goal03-oft-synthetic-new --output .tmp/goal03-oft-synthetic-new.json
~~~

The downloads require space for the CPU environment, 369,517,930 bytes of component weights, small processor assets and temporary installation files. Use fresh paths. CPU and library differences can affect numerical hashes.
