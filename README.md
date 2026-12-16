# Agent-Conditioned Action Adapter

ACAA studies how a learned continuous-action policy can use a robot-use agent's internal representations after an actual tool interaction.

[Concept](research/CONCEPT_V0.1.md) · [Concept manuscript PDF](paper/Agent-Conditioned-Action-Adapter_v0.1.pdf) · [Technical report](paper/main.tex) · [Benchmark](research/BENCHMARK.md) · [Research timeline](research/RESEARCH_TIMELINE.md) · [Research log](research/RESEARCH_LOG.md) · [中文说明](research/README.zh-CN.md)

## Research motivation

A robot may see the same two objects and receive the same instruction while a tool result or earlier interaction determines the correct target. This project tests whether a policy can act on that context through a learned interface.

## Core research question

> How can learned continuous-action policies directly leverage the reasoning, memory, and tool-interaction context of general-purpose robot-use agents, without requiring these contexts to be re-encoded as explicit textual subgoals?

## Architecture

![Agent handoff and action adapter](research/figures/architecture.svg)

The frozen Fast-RUA model executes a prompted tool call. The actual return is replayed through the model. The adapter receives selected hidden states, current RGB and proprioception. The waypoint controller produces normalized continuous actions.

## Agent-to-policy interface

![Compared information routes](research/figures/interfaces.svg)

All informed interfaces start with the same controlled evidence. The textual subgoal is a deterministic rendering of the returned descriptor. Full text and structured fields are separate baselines. The latent route uses four model layers after the tool return.

## Research hypotheses

- Context can change the correct action when the current observation is fixed.
- A learned sidecar can use post-return states for paired manipulation.
- Text and structured interfaces may perform as well as or better than latent states.
- End-to-end latency depends on agent generation, tool execution, replay and policy inference.
- The original agent route can remain available with a frozen backbone.

## Research roadmap

| Status | Evidence |
|---|---|
| Proposed | Autonomous tool selection, broader tasks and multiple training seeds |
| Implemented | Five interfaces, a paired benchmark, waypoint control and a last-layer ablation |
| Experimentally validated | Prompted tool execution, post-return extraction, trained checkpoints and validation rollouts |
| Ongoing | Full paired test evaluation and stage-one technical report |
| Failed | The first direct-action closed-loop pilot and unguarded latent release |

## Research timeline

The first public commit was [b74ff1c](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/commit/b74ff1cc186e3221397c32abd099b2325c77ca93) on 2026-12-16 at 05:47:29 UTC. The [v0.1-concept release](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.1-concept) preserves the initial proposal. See the [timeline](research/RESEARCH_TIMELINE.md) for later evidence.

## Implementation

The repository contains the adapter, controlled tool dispatch and provenance capture, training and simulator evaluation. Models, raw images and external assets are acquired separately under their own terms. The agent is prompted to use the controlled tools. The two context families reuse expert demonstrations.

## Experimental results

G3 and G4 produced 100 successful expert trajectories and 200 real tool calls in task 0. G8 and G9 added a held-out task with 20 complete pairs per context family after four expert failures. The first direct-action pilot failed in all 16 episodes.

The waypoint controller and shared release guard were evaluated on six validation scenes. The latent arm achieved 23 of 24 episode successes. Full test results are being collected. See the [validation summary](research/runs/G12_20261216_validation_summary.json), [training curves](research/figures/waypoint_validation.svg) and [failure analysis](research/NEGATIVE_RESULTS.md).

In ten live trials per interface, median observation-to-action time was 1.281 s for full text and 1.567 s for latent context. The measurements include actual agent calls and tool dispatch, with replay for the latent route. They exclude camera acquisition and reset. [Timing and regression report](research/runs/G11_20261216_002_interfaces.json)

## Demo videos

Recorded simulator clips will be linked with their run and target identifiers when the paired evaluation is complete. No generated video is used as experimental evidence.

## Reproduction instructions

Run CPU checks from the repository root.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

The [benchmark guide](research/BENCHMARK.md) covers the simulator, data capture, training and evaluation. The [controller note](research/WAYPOINT_CONTROLLER.md) describes the shared release guard. Use an idle GPU and separate environments for the pinned agent and simulator. External weights and assets are not included.

## Citation

Use [CITATION.cff](CITATION.cff) for the public concept. The confirmed public author identifier is Lyan-X. No DOI has been assigned.

## License

No project-wide license has been selected pending confirmation of licensing authority. Third-party models, software and assets retain their respective terms. See [attribution](research/ATTRIBUTION.md).

## Acknowledgments

This work uses Fast-RUA and LIBERO. Related methods and their overlap are reviewed in [related work](research/RELATED_WORK.md).
