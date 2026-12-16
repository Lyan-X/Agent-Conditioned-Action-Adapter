# Agent-Conditioned Action Adapter

**ACAA · Concept v0.1 · Research proposal**

[Concept v0.1](research/CONCEPT_V0.1.md) · [Experiment protocol](research/EXPERIMENT_PROTOCOL.md) · [Research timeline](research/RESEARCH_TIMELINE.md)

How can a learned continuous-action policy use a robot agent’s task reasoning, interaction history and tool results without first asking the agent to write a new textual subgoal?

Imagine two identical views of a table. The instruction in both trials is “Move the customer’s cup to the tray.” A lookup tells the agent which cup belongs to the customer. If the lookup changes, can the policy switch targets while the image, instruction and robot state stay fixed?

## Proposed interface

1. A robot agent queries a tool and incorporates its return into the model input.
2. An adapter reads contextual hidden states after the return, before any new motion subgoal is generated.
3. A learned policy combines the adapter output with live camera images and proprioception to predict continuous action chunks.

The first study will compare this interface with generated subgoals, full text and structured fields from the same evidence. We will measure paired task success and the time from observation to the first executable action. A no-context control tests whether the task requires the evidence at all.

## Research status

The proposal and evaluation design are public. Agent integration, training, checkpoints and closed-loop results are pending. We make no claim of priority, speedup or improved success. This release covers research documents only. No code license has been selected.

## 中文说明

ACAA 研究通用机器人智能体如何把任务推理、交互历史和工具查询结果传递给连续动作策略。第一项实验固定视觉场景、原始指令和机器人状态，只改变工具返回的目标归属。我们将比较不同接口能否让机器人正确切换目标，以及各自需要多少响应时间。当前版本记录研究构想与实验计划，尚无 ACAA 实验结果。
