# Goal 03 research record

## Current recovery evidence

[English report](GOAL03_RECOVERY_REPORT.md) · [中文总结](GOAL03_RECOVERY_REPORT.zh-CN.md) · [Personal Learning Review](PERSONAL_LEARNING_REVIEW.md)

The pinned official checkpoint ran on a single verified idle RTX 4090. Native B0 and integrated B1 each succeeded on 19/20 paired Spatial states. The standard language, exposed context and drawer experiments preserve their raw outputs and post-hoc format controls. Independent held-out transfer is unverified.

[Native regression](OFT_NATIVE_REGRESSION_REPORT_001.md) · [Standard raw](STANDARD_001_ANALYSIS.json) · [Standard normalized](STANDARD_001_NORMALIZED_ANALYSIS.json) · [Context development](DEVELOPMENT_001_ANALYSIS.json) · [Prompt control](CANONICAL_001_ANALYSIS.json) · [Drawer raw](DRAWER_AGENT_001_ANALYSIS.json) · [Drawer normalized](DRAWER_AGENT_001_NORMALIZED_ANALYSIS.json) · [Push](PUSH_AGENT_001_ANALYSIS.json) · [GC normalized](CANONICAL_001_NORMALIZED_ANALYSIS.json) · [Simulator video](videos/demo_drawer_001.mp4)

The entries below record earlier work in chronological context. Statements about unrun rollouts or resource blocks describe their original dates.

- [Goal and boundaries](GOAL03.md)
- [Protocol](PROTOCOL.md)
- [Resource audit](RESOURCE_AUDIT.md)
- [Official checkpoint lock](openvla_model_lock.json)
- [Official task inventory](libero_task_inventory.json)
- [Fast-RUA pilot 001](S2_PILOT_001.md)

The independent code lives in src/acaa_goal03. The task inventory is derived from LIBERO commit 8f1084e3132a39270c3a13ebe37270a43ece2a01 using the official default task order. Skill tags are lexical candidates and require physical validation.

No learned OpenVLA rollout has been completed. Privileged procedural context controls and real S2 text evaluations are available. The 50 GiB combined budget covers the checkpoint alone, but the shared filesystem reserve currently prevents deployment. All historical results remain frozen. The research branch is publicly available.

## Current handoff

- [Chinese research report](REPORT.zh-CN.md)
- [Reproduction guide](REPRODUCTION.md)
- [Diagnostic summary](DIAGNOSTIC_SUMMARY.json)
- [Model audit](MODEL_AUDIT.md)
- [CPU matrix protocol](CPU_ORACLE_MATRIX_PROTOCOL.md)
- [Setup failures](SETUP_FAILURES.md)

Status remains partial. The official OpenVLA rollouts have not run. The local CPU oracle and S2 language diagnostics are separate from the planned physical benchmark.

- [Supplied-context and plain-text review](S2_PLAIN_AUDIT.json)
- [First supplied-transcript failure](S2_SUPPLIED_001_REVIEW.md)
- [Retry failure](S2_SUPPLIED_RETRY_REVIEW.md)
- [Recorded telemetry videos](videos/manifest.json)

- [Official OFT CPU component and integration audit](OFT_CPU_AUDIT.md)

- [Fixed-scene S2 tool-ID pilot](S2_ID_GRID_REPORT.md)

## Latest verification

[Stage report](REPORT.zh-CN.md) and [acceptance](ACCEPTANCE.md) remain **PARTIAL / BLOCKED**. The official 7B closed-loop evaluation has not run.

[Tool-format intervention](S2_FORMAT_GRID_REPORT.md) · [Procedural loop and scene audit](INTEGRATION_AND_SCENE_AUDIT.md) · [Latest resource snapshot](RESOURCE_AUDIT.md)

## Paired development follow-up

[Cross-skill and context report](PAIRED_CONTEXT_REPORT.md) · [Resource postflight](RESOURCE_POSTFLIGHT_20261219.json) · [State video audit](PRIVILEGED_VIDEO_AUDIT.json)

## Current status

[Aligned S2 results](PAIRED_ALIGNED_S2_RESULTS_001.json) and the [research log](../RESEARCH_LOG.md) distinguish semantic completeness, clean tool traces, and recovery after errors. The [stage report](GOAL03_ALIGNED_STAGE_REPORT_001.md) records the earlier assessment. The native pretrained S1 rollout is still unrun. See the latest log entry for the current 50 GiB project budget and shared-space gate.

## Unprompted tool submission

[Matched S2 report](S2_UNGUIDED_SUBMISSION_REPORT.md) records 48 new generations, their failures and the guided comparison. This is an exploratory text-only evaluation. The native OpenVLA-OFT rollout remains unrun.
