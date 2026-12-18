# Fixed-scene Fast-RUA tool-ID pilot

## Design

The [protocol](S2_ID_GRID_PROTOCOL.json) and source hashes were committed before the model run. Four fixed ID mappings were tested for C3 multi-tool composition across three skills, two goal variants and G/G+ for 48 generations. The same three previously exposed procedural camera frames were reused. The model, prompts, tool guidance, submission tool, decoding and bfloat16 precision were held fixed.

The primary endpoint requires the ordered order, product and destination lookups with correct argument propagation and no tool errors. An additional recovery measure removes error calls before checking the chain. Semantic labels were assigned after reading the outputs and are pinned to the raw source hash. P denotes complete target and destination, A ambiguous, and F incorrect.

## Results

| Arm | Completed | P | A | F | Strict linked | Linked after errors removed | P and strict linked |
|---|---:|---:|---:|---:|---:|---:|---:|
| G | 24/24 | 20/24 | 1/24 | 3/24 | 16/24 | 24/24 | 12/24 |
| G+ | 24/24 | 22/24 | 1/24 | 1/24 | 8/24 | 24/24 | 8/24 |

G and G+ produced 8 and 16 invalid tool calls respectively. The recorded failures include calls to an unregistered function named `function` followed by valid lookups. The final text can therefore be correct despite an invalid earlier call. The paired semantic transitions were 20 P to P, two F to P, one F to F and one A to A.

The four mappings share the same frame and goal for each skill. Outputs often repeat exactly. These counts describe this fixed pilot and do not provide independent-scene confidence intervals. The language labels are post hoc. No S1 inference, execution success, or hidden-state advantage was measured.

## Resources and provenance

One preflighted idle RTX 4090 was used. The model generated 300.99 seconds of measured generation time and loaded in 5.556 seconds. This excludes other end-to-end overhead. The process exited and the selected GPU returned to 18 MiB and 0% utilization at the next observation. The two project sizes were unchanged. Server filesystem free space was then 500,723,712 bytes. No model or result files were deployed to the server.

[Raw run](runs/g03_20261218_230200_s2_id_grid_001.jsonl) · [Tool-chain verification](S2_ID_GRID_REVIEW.json) · [Post-hoc annotations](S2_ID_GRID_SEMANTICS.json)

## Reproduction

From the repository root, use a fresh D: workspace and a checked idle authorized GPU. The launcher verifies the preregistered source and capture hashes, sends the source and images through SSH in memory, and creates new local output and log files. It does not reserve a GPU. Supply the authorized server and paths through arguments. Provide any known reserved UUIDs with repeated `--reserved-uuid`.

~~~powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
& $Python -B scripts/run_goal03_s2_id_grid.py --check-only
& $Python -B scripts/run_goal03_s2_id_grid.py --execute --server $Server --python-path $RemotePython --model-path $RemoteModel --project-root $RemoteProject --peer-project-root $PeerProject --reserved-bytes $ReservedBytes --gpu-index $GpuIndex --egl-index $EglIndex
& $Python -B -m acaa_goal03.skill_s2_id_review --input research/goal03_language/runs/g03_20261218_230200_s2_id_grid_001.jsonl --protocol research/goal03_language/S2_ID_GRID_PROTOCOL.json --output .tmp/goal03-id-review-new.json
& $Python -B -m acaa_goal03.skill_s2_id_semantics --input research/goal03_language/runs/g03_20261218_230200_s2_id_grid_001.jsonl --protocol research/goal03_language/S2_ID_GRID_PROTOCOL.json --output .tmp/goal03-id-semantics-new.json
~~~

The semantic script accepts the exact recorded source bytes. A new run needs a separate review if its outputs differ.
