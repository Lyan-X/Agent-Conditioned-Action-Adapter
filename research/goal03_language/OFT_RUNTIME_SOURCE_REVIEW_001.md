# OpenVLA-OFT runtime source review

Date 2026-12-20 UTC. This review compares the pinned upstream source with the Goal 03 bridge. It records source-level evidence and deployment progress. The pretrained closed-loop result remains unmeasured.

## Source checks

- The [upstream episode](https://github.com/moojink/openvla-oft/blob/e4287e94541f459edc4feabc4e181f537cd569a8/experiments/robot/libero/run_libero_eval.py) resets the environment, restores the supplied state, waits for stabilization, queries eight-action chunks, applies the official action conversion and stops on `done`.
- The [thin loop](../../src/acaa_goal03/openvla_bridge.py) uses the same upstream preprocessing, action function and conversion. It has its own queue and loop. The first processed observation, action block, executed trace and outcome can be compared by the [native pair audit](../../src/acaa_goal03/native_pair_audit.py). Source agreement still needs a trained-model runtime check.
- The pinned [LIBERO wrapper](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/envs/env_wrapper.py) forwards `step`. The [base domain](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/envs/bddl_base_domain.py) replaces the underlying done flag with `_check_success()`. Task-specific implementations evaluate the BDDL goals. The episode success flag follows that convention.
- The [upstream action interface](https://github.com/moojink/openvla-oft/blob/e4287e94541f459edc4feabc4e181f537cd569a8/experiments/robot/openvla_utils.py) uses both camera views and normalizes proprioception. It mutates the prepared observation's state field. The bridge hashes the first observation before calling it. A later-query image equality claim requires additional evidence.
- The [model implementation](https://github.com/moojink/openvla-oft/blob/e4287e94541f459edc4feabc4e181f537cd569a8/prismatic/extern/hf/modeling_prismatic.py) returns L1 actions through a CPU NumPy conversion. The bridge's inference timer surrounds the action call. It includes preprocessing and audit overhead and excludes S2, camera acquisition and reset. Measure end-to-end latency separately.

## Deployment and publication boundary

The three pinned source checkouts and isolated Python environment completed installation, and pip check passed. The first checkpoint file was verified before an event-recording error stopped the initial download. The remaining checkpoint files and pretrained rollouts are pending. No performance or peak-VRAM result is available.

The session record currently includes a GPU UUID and errors may contain private paths. Preserve the private original, then review and redact identifiers and exception text before publishing any output. Record the source and sanitized hashes separately. Preserve numeric traces, model and source identities, task and state IDs, and failure statuses. Re-run the paired audit against the sanitized records and retain the private evidence for independent inspection.

## Next verification

Run one matched B0/B1 pilot on one freshly verified idle RTX 4090. Check checkpoint hashes, EGL mapping, image orientation, action shape and gripper conversion, first observation and success. Then run ten Spatial tasks with two official states per arm. Use the native pair audit for all 20 pairs. Preserve mismatches, including those attributable to reset or runtime nondeterminism. The [earlier CPU smoke](OFT_NATIVE_LOOP_PARITY_REPORT.md) remains limited to a random tiny model and procedural scenes.

## Additional launch-chain finding

The [context S2 entry](../../src/acaa_goal03/context_s2.py) imports the historical bridge's 20 GiB storage check directly. The [guarded check](../../src/acaa_goal03/openvla_bridge_guarded.py) implements the current 50 GiB combined limit and 50 GiB free-space reserve. As project usage grows, the old S2 entry can reject a launch that is within the current authorization. This is a code-path finding. A new guarded S2 entry and a regression test are needed before resuming that path. The original hashed source should remain unchanged. The existing read-only S1 entry already installs the guarded check in its bridge.
