# Agent-Conditioned Action Adapter (ACAA)

[Project page](https://lyan-x.github.io/Agent-Conditioned-Action-Adapter/) · [ACAA](https://lyan-x.github.io/Agent-Conditioned-Action-Adapter/acaa/) · [Residual concept](https://lyan-x.github.io/Agent-Conditioned-Action-Adapter/residual/) · [Benchmark](https://lyan-x.github.io/Agent-Conditioned-Action-Adapter/benchmark/) · [Publications](https://lyan-x.github.io/Agent-Conditioned-Action-Adapter/publications/) · [中文](README.zh-CN.md)

A research series investigating how robot-use agents transfer contextual information to continuous-action policies.

[![Paired scripted expert demonstrations](docs/assets/images/paired-overview.png)](https://lyan-x.github.io/Agent-Conditioned-Action-Adapter/benchmark/)

## Overview

The original ACAA prototype conditions a learned waypoint policy on selected agent states, with a shared controller executing the waypoints. The public Residual page describes a complementary research concept that retains the language path. Detailed Residual artifacts remain private.

## Findings and limitations

- In the controlled Task 0 study, four-layer states scored 18/20 paired successes for both tool and history contexts. Full text scored 19/20 and 20/20. Task 1 paired success was 0/20 for every interface.
- Native and integrated OpenVLA-OFT each scored 19/20 in the exposed Spatial regression. Raw agent language scored 1/20 and post-hoc normalized language 19/20.
- Four selected layouts provide eight successful scripted expert demonstrations. A visible-plate language diagnostic scored 1/2 individual successes and 0/1 paired successes.

These findings do not establish general hidden-state superiority. The studies use small development sets and shared controllers. The formal holdout remains sealed.

## Evidence and demonstrations

[Claim–evidence matrix](research/project_page/CLAIM_EVIDENCE_MATRIX_G061.md) · [Media provenance](research/project_page/MEDIA_MANIFEST.json) · [Replay audit](research/project_page/REPLAY_AUDIT_G061.md) · [Goals 03–05 report](research/project_page/GOAL03_05_PUBLIC_REPORT.md) · [Stage 2 acceptance](research/stage2/ACCEPTANCE.md) · [Research timeline](research/RESEARCH_TIMELINE.md)

The paired videos show scripted experts. Two Stage 2 clips are supplementary frozen-policy CPU reproductions, with original policy input resolution retained. The drawer clip is a selected development run. The replay audit describes the verification limits.

## Reproduction

See [research reproduction](research/REPRODUCTION.md) and [website checks](docs/README.md). Run `python scripts/check_portal.py --static` and `python scripts/verify_checksums.py` to check the public assets and frozen evidence.

## Reports and citation

[Stage 2 technical report](paper/Agent-Conditioned-Action-Adapter_stage2.pdf) · [Stage 1 technical report](paper/Agent-Conditioned-Action-Adapter_stage1.pdf) · [Citation file](CITATION.cff)

## Attribution

The website adapts [Nerfies](https://nerfies.github.io/) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See [website attribution](docs/ATTRIBUTION.md) for upstream terms. No project-wide license has been selected.
