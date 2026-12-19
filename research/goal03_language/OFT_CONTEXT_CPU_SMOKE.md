# CPU context-loop integration smoke test

Date 2026-12-19

The [registered protocol](OFT_CONTEXT_CPU_SMOKE_PROTOCOL.json) tested the F and T text paths on one procedurally initialized LIBERO task. Both paths received the same text. The model used the pinned upstream OFT implementation with two randomly initialized tiny vision backbones and a two-layer, 64-dimensional language model. The action head and proprioception projector were random as well. Computation used CPU bfloat16. The OpenCV resize replaced upstream TensorFlow resizing.

The [successful integration run](runs/g03_20261219_oft_context_cpu_smoke_002.json) checked identical initial observations, first action chunks and executed traces. Both paths made one two-view processor call and produced an 8 × 7 finite action block. Each ran 10 stabilization steps and 8 control steps, then timed out. No telemetry errors were recorded. The run took about 34 seconds. The first attempt [failed before simulation](runs/g03_20261219_oft_context_cpu_smoke_001_failure.json) due to an import error, which was fixed in a subsequent commit.

This is an engineering smoke test. It uses no official initial-state file, pretrained VLM, real S2 generation, or formal holdout. It provides no evidence of native OpenVLA-OFT success or F/T equivalence under the trained checkpoint. The native S1 evaluation remains unrun.

## Reproduction

Prepare the isolated CPU OFT environment, pinned sources and processor assets described in [the CPU audit](OFT_CPU_AUDIT.md). The simulator site-packages directory must also be available. Run from the repository root in the CPU environment, choosing new output and work paths. Keep all caches on D:.

~~~text
python -B -m acaa_goal03.oft_context_cpu_smoke --upstream .tmp/openvla-oft-upstream --libero .tmp/libero-upstream --sim-site .tmp/goal03-sim-venv/Lib/site-packages --assets .tmp/goal03-oft-processor-assets-001 --lock research/goal03_language/openvla_model_lock.json --registry research/goal03_language/candidate_registry.json --protocol research/goal03_language/OFT_CONTEXT_CPU_SMOKE_PROTOCOL.json --work-dir .tmp/<new-run> --output .tmp/<new-run>.json
~~~
