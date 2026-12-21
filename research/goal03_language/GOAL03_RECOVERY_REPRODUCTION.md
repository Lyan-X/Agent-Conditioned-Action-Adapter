# Goal 03 recovery reproduction

The [research report](GOAL03_RECOVERY_REPORT.md) records the tested conditions. The [model lock](openvla_model_lock.json) and [bridge](../../src/acaa_goal03/openvla_bridge.py) pin the official model and source revisions. Obtain upstream weights and dependencies under their own terms. Use a fresh isolated environment and preserve existing runs.

## Offline verification

From the repository root, put `src` on the Python import path. The following commands write new analysis files to the chosen working directory. The tests require no model weights.

~~~text
python -B -m acaa_goal03.context_analysis --output <new-development-analysis.json>
python -B -m acaa_goal03.canonical_evidence research/goal03_language <new-gc-analysis.json>
python -B -m acaa_goal03.canonical_normalized_evidence research/goal03_language <new-gcn-analysis.json>
python -B -m acaa_goal03.standard_evidence research/goal03_language <new-standard-analysis.json> --normalized
python -B -m acaa_goal03.drawer_agent_evidence research/goal03_language <new-drawer-analysis.json> --normalized
python -B -m acaa_goal03.push_agent_evidence research/goal03_language <new-push-analysis.json>
python -B -m unittest discover -s tests
~~~

To verify the aligned input evidence with the recorded PNG bytes, run

~~~text
python -B -m acaa_goal03.verify_aligned_processor --verify research/goal03_language/PAIRED_ALIGNED_PROCESSOR_AUDIT_001.json
python -B -m acaa_goal03.verify_dual_input --verify research/goal03_language/PAIRED_DUAL_INPUT_AUDIT_002.json
~~~

The analysis readers verify compressed stream hashes and source identities. The public streams retain generated language, tool results and numerical traces. Raw machine logs, camera captures and model weights remain outside the public repository.

## Native regression

Use the isolated inference environment described by the [dependency list](../../requirements/goal03-openvla-inference.txt). Supply the pinned OpenVLA-OFT, Transformers and LIBERO checkouts, the locked official checkpoint and a fresh project-owned run directory. The resource guard checks the combined project budget and shared reserve. Select one idle RTX 4090 and verify its CUDA and EGL indices before execution. Keep temporary files and caches within the authorized project directory.

In the following shell example the variables refer to the operator's authorized paths and verified indices. Each output and overlay must be new. The two arms run sequentially.

~~~bash
for ARM in B0 B1; do
  python -B -m acaa_goal03.verified_openvla_nvidia \
    --upstream "$OFT_SOURCE" --transformers-source "$TRANSFORMERS_SOURCE" \
    --libero-source "$LIBERO_SOURCE" --checkpoint "$CHECKPOINT" \
    --lock "$REPO/research/goal03_language/openvla_model_lock.json" \
    --overlay "$RUN/overlay_$ARM" --output "$RUN/$ARM.jsonl" \
    --project-root "$PROJECT" --peer-project-root "$PEER_PROJECT" \
    --reserved-bytes "$RESERVED_BYTES" --gpu-index "$GPU" --egl-index "$EGL" \
    --suite libero_spatial --task-ids 0,1,2,3,4,5,6,7,8,9 --states 0,1 \
    --arm "$ARM" --execute || break
done
~~~

The operator supplies any required GPU exclusion UUIDs with repeated `--reserved-uuid` arguments. The evaluated checkpoint uses the official two-camera, proprioceptive L1 configuration. The native and thin loops share the same source and normalization statistics.

## Language handoff

[Standard capture](../../src/acaa_goal03/standard_capture_egl.py) creates a fresh capture directory for Spatial states 0 and 1. Its RGB hashes are checked again during replay. The S2 model must be the pinned Fast-RUA revision and the S1 checkpoint must match the lock.

~~~bash
python -B -m acaa_goal03.standard_capture_egl \
  --libero-source "$LIBERO_SOURCE" --config-dir "$RUN/capture_config" \
  --output-dir "$RUN/capture" --project-root "$PROJECT" \
  --peer-project-root "$PEER_PROJECT" --reserved-bytes "$RESERVED_BYTES" \
  --gpu-index "$GPU" --egl-index "$EGL" --execute

python -B -m acaa_goal03.standard_run s2 \
  --capture-dir "$RUN/capture" --model "$S2_MODEL" \
  --project-root "$PROJECT" --peer-project-root "$PEER_PROJECT" \
  --reserved-bytes "$RESERVED_BYTES" --gpu-index "$GPU" --egl-index "$EGL" \
  --execute > "$RUN/s2.jsonl"

python -B -m acaa_goal03.standard_run replay \
  --upstream "$OFT_SOURCE" --transformers-source "$TRANSFORMERS_SOURCE" \
  --libero-source "$LIBERO_SOURCE" --checkpoint "$CHECKPOINT" \
  --lock "$REPO/research/goal03_language/openvla_model_lock.json" \
  --overlay "$RUN/overlay_standard" --output "$RUN/standard.jsonl" \
  --capture "$RUN/capture/capture.json" --s2-records "$RUN/s2.jsonl" \
  --arm G+ --project-root "$PROJECT" --peer-project-root "$PEER_PROJECT" \
  --reserved-bytes "$RESERVED_BYTES" --gpu-index "$GPU" --egl-index "$EGL" --execute
~~~

For the post-hoc control, use a new overlay and output and add `--normalize` to the replay command. Keep the original generation stream unchanged. The [normalizer](../../src/acaa_goal03/standard_language_normalization.py) uses the generated text alone.

## Context and skills

The candidate registry and model lock retain their original CRLF bytes because historical protocol hashes reference them. Git attributes preserve these bytes on every platform. Use Pillow 11.3.0 for the aligned-frame checks. The [recorded PNGs](figures/paired_aligned_frames_001/) preserve the original compressed bytes. The portable input verifier checks their hashes and decoded RGB against the locked protocol, allowing platform-specific PNG compression.

The [development protocol](DEVELOPMENT_CONTEXT_PROTOCOL.md) and [manifest](DEVELOPMENT_001_MANIFEST.json) identify the four exposed layouts. The [development validator](../../src/acaa_goal03/development_context.py) restricts this path to registered development scenes. The [canonical prompt](../../src/acaa_goal03/canonical_context.py) and [normalized replay](../../src/acaa_goal03/canonical_normalized_replay.py) provide the additional language controls. The [drawer](../../src/acaa_goal03/drawer_agent.py) and [push](../../src/acaa_goal03/push_agent.py) entries document their one-layout diagnostic schedules.

The registered independent test remains sealed. Cross-project exclusion provenance and paired physical feasibility must be established before any formal evaluation. The selected [video](DEMO_VIDEO_001.json) is a separate demonstration replay and is excluded from the statistics.
