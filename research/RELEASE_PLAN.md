# Research release plan

Release names identify completed evidence, not calendar promises. A release is created only after the corresponding files/commits are public and verified on GitHub.

| Version | Entry criteria | Contents |
|---|---|---|
| `v0.1-concept` | Concept, novelty boundary, research protocol and honest status reviewed | README, Concept v0.1, citation metadata, timeline, related work; explicitly no validated results |
| `v0.2-architecture` | Exact model/action contract and context provenance schema reviewed | Architecture, mathematical definitions, model/token contract and diagrams |
| `v0.3-prototype` | Runnable adapter/context implementation with checks and documented license status | Code, configs, tests, exact reproduction instructions and license status |
| `v0.4-benchmark` | Paired counterfactual benchmark constructed with a leakage audit and source attribution | Dataset manifest/generator, split hashes, evaluator and protocol |
| `v0.5-closed-loop` | Trained/reloaded checkpoint and initial closed-loop simulation evidence | Checkpoint pointer/hash (not bundled restricted weights), results and videos |
| `v0.6-comparison` | Text, structured and latent interface comparisons with controls/ablations | Full tables, uncertainty, latency/resource measures and failures |
| `v0.9-preprint` | Complete manuscript and evidence internally reviewed | Preprint-ready paper and artifacts; external submission requires separate confirmation |
| `v1.0` | Final validated, documented and reproducible study | Stable code, data lineage, report, citation and archival record |

Release descriptions will state changes since the previous version, experiment status, limitations, reproduction steps and related paper/report. No tag or DOI is assigned until the real release/archive exists.

## Published milestones

- [v0.1-concept](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.1-concept) records the initial concept.
- [v0.2-architecture](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.2-architecture) records the agent contract.
- [v0.3-prototype](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.3-prototype) records the paired benchmark and direct-action pilot.
- [v0.4-benchmark](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.4-benchmark) records the waypoint benchmark and validation work.
- [v0.5-closed-loop](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.5-closed-loop) records the fixed primary matrix, controls and actual simulator recordings. Its tag points to [6903469](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/commit/6903469103b7669126bd38b1c1a0705d08cd6711).

[v0.6-comparison](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.6-comparison) published the Stage 1 report, comparison evidence and policy archive on 2026-12-16 UTC. The project-wide license remains undecided pending confirmation of licensing authority.

[v0.6.1](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.6.1) was published at 2026-12-16 18:00:46 UTC. It fixes clean-checkout test setup and preserves the v0.6 scientific evidence. [CI](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/actions/runs/49865954795) passed.
