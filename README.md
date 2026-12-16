# Agent-Conditioned Action Adapter

**ACAA** is an open study of how a learned continuous-action policy can use the contextual representations of a robot-use agent after real tool interactions.

[Concept v0.1](research/CONCEPT_V0.1.md) · [Experiment protocol](research/EXPERIMENT_PROTOCOL.md) · [Research timeline](research/RESEARCH_TIMELINE.md) · [Research log](research/RESEARCH_LOG.md) · [Technical manuscript](paper/main.tex)

## Overview

Robot-use agents interpret goals, call tools and incorporate feedback. A continuous-action policy can consume images, robot state and an explicit instruction. ACAA tests an additional interface that exposes selected contextualized agent states to a learned action adapter.

## Research motivation

Imagine two identical views of a table and the same instruction, “Move the customer’s cup to the tray.” A lookup identifies the customer’s cup. If the lookup changes, can the policy switch targets while the image, instruction and robot state stay fixed? This example describes the proposed experiment.

## Core research question

> How can learned continuous-action policies directly leverage the reasoning, memory, and tool-interaction context of general-purpose robot-use agents, without requiring these contexts to be re-encoded as explicit textual subgoals?

## Architecture

§§§text
Task + observation + interaction history
                 |
          Robot-use agent
          |             |
   actual tool call     original language/tool route
          |
   returned result -> updated model input
          |
   selected contextual hidden states
          |
   trainable action adapter <- current image + robot state
          |
   continuous action chunk -> controller
§§§

## Agent-to-policy interface

The agent interprets the task and executes registered calls. The policy produces bounded continuous controls from its inputs. The adapter projects selected hidden states and cross-attends to them alongside current visual features. The first model gate reads states after the executed tool return has been reprocessed. External memory becomes available only when supplied to the model.

The [compatibility report](research/runs/G1_20261216_008.json) records a prompted native Python tool call, actual execution of a read-only simulator-state query, and a subsequent model forward. Five layers were captured over the tool-return span, with shape 5 × 193 × 2560. This single gate does not establish task reasoning, target selection or manipulation performance.

## Research hypotheses

- Context after a real tool return contains information relevant to action selection.
- A learned adapter can use that information when current observations and instructions are fixed.
- Under matched evidence, latent conditioning may be competitive with complete text and structured fields.
- Any efficiency benefit depends on measured end-to-end time, including agent inference and tool execution.
- A sidecar can preserve the original agent tool and language route, subject to evaluation.

## Related work

[ActMem](https://arxiv.org/abs/2611.25461) already conditions a continuous action expert on latent history-derived memory. [Unified-RUA](https://arxiv.org/abs/2612.16356) integrates tool use and continuous trajectories. [RoboLive](https://arxiv.org/abs/2612.15093) probes VLM internals for action targets. The candidate contribution is a controlled interface study with executed tool returns and paired counterfactual actions. The [related-work review](research/RELATED_WORK.md) discusses other close methods.

## Research roadmap

1. **Proposed** — matched tool and history counterfactual tasks, with negative controls.
2. **Implemented** — tensor-level adapter, provenance helpers, and pinned Fast-RUA compatibility gate.
3. **Experimentally validated** — one prompted native tool execution and post-return hidden-state capture on a recorded LIBERO observation.
4. **Implemented** — two controlled context families, 100 successful scripted demonstrations and 200 actual tool calls. Four policy interfaces have trained checkpoints.
5. **Ongoing** — held-out closed-loop comparisons, control diagnostics, ablations and the technical report.

## Research timeline

The first public commit was recorded on 2026-12-16 at 05:47:29 UTC. [v0.1-concept](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.1-concept) preserves the initial proposal. The [timeline](research/RESEARCH_TIMELINE.md) distinguishes proposal, document, commit and run dates.

## Implementation

The prototype contains a cross-attention action adapter, context records, masked action loss and checkpoint helpers. The real Fast-RUA gate uses a pinned checkpoint and the upstream tool schema and sandbox with a custom read-only dispatcher. The checkpoint is downloaded separately under its own terms. The gate used PyTorch's fallback attention implementation.

## Experimental results

The compatibility gate passed on one RTX 4090. One prompted tool call returned recorded simulator proprioception and the replay yielded 33 hidden-state entries. The measured replay forward took 0.279 seconds and peak PyTorch allocated memory was 10.24 GiB. This is a single compatibility measurement. The [paired benchmark](research/BENCHMARK.md) contains 50 initial scenes and two controlled context families. Four policies were trained on fixed splits. The first one-scene closed-loop pilot failed in all 16 episodes, so a full success-rate comparison remains pending.

![Measured validation losses](research/figures/training_validation.svg)

[Training report](research/runs/G5_20261216_002_training.json) · [Benchmark summary](research/runs/G3_G4_20261216_summary.json)

## Demo videos

No successful ACAA closed-loop video is available. Future videos will be recorded from actual simulator or robot executions with linked run records.

## Reproduction instructions

Run the CPU unit tests from the repository root.

§§§bash
python -m pip install -e .
python -m unittest discover -s tests -v
§§§

For the model gate, prepare a separate Python environment and download the pinned public checkpoint. The weights and upstream harness are not included in this repository.

§§§bash
bash scripts/setup_backbone.sh
.venv/bin/python scripts/fetch_backbone.py --output models/Fast-RUA-4B-SFT
§§§

Use the [Fast-RUA harness](https://github.com/roboterax/Fast-RUA) at revision §ff50c03655fc18ed111396f810a199d93b56a0b9§ and a configured LIBERO runtime to create a scene with §scripts/probe_libero.py§. Then run §scripts/fast_rua_gate.py§ with §--model§, §--harness§, §--scene§ and a new §--output§ directory. Select a verified idle CUDA device before launching. See the [protocol](research/EXPERIMENT_PROTOCOL.md) for the evaluation contract.

## Citation

Use [CITATION.cff](CITATION.cff) to cite the public concept. The confirmed public author identifier is Lyan-X. No DOI has been assigned.

## License

No project-wide code license has been selected. A license will be added after authority to grant it is confirmed. External models, code and datasets retain their respective terms.

## Acknowledgments

This research builds on the public Fast-RUA and LIBERO ecosystems and the related work cited in the manuscript.

## 中文研究说明

ACAA 研究通用机器人智能体如何将实际工具返回和交互历史形成的内部表征传递给连续动作策略。当前已完成一次 Fast-RUA 原生工具调用与返回后隐藏状态提取验证。已完成配对基准采集和四种接口训练。首次单场景闭环试验全部失败，正在诊断并推进留出场景对照。所有实验状态、失败记录和复现条件见[公开研究日志](research/RESEARCH_LOG.md)。
