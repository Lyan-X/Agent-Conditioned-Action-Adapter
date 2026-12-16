# OpenRUA — coding agents through native robot software interfaces

**Source:** Chu et al., *OpenRUA: Robot-Use Agents Are Zero-Shot Visuomotor Policies*, arXiv:2610.02459v1 (2026-10-01).

OpenRUA gives off-the-shelf coding agents terminal access to ROS 2 documentation and native interfaces, with a minimalist workspace instead of a bespoke action abstraction. The agent writes code to inspect sensory files and control the robot. The reported evaluation uses Claude Opus 5 and is not an open local checkpoint contract.

This establishes that a RUA's tool/coding loop can itself act as a visuomotor policy. It is useful as a harness-level comparison but cannot supply ACAA's local hidden-state backbone without another model. Keep the distinction between an external coding agent and a locally inspectable RUA checkpoint explicit.

Source: https://arxiv.org/abs/2610.02459
