# Agent-Conditioned Action Adapter（ACAA）

[学术主页](https://lyan-x.github.io/Agent-Conditioned-Action-Adapter/) · [原始 ACAA](https://lyan-x.github.io/Agent-Conditioned-Action-Adapter/acaa/) · [Residual 构想](https://lyan-x.github.io/Agent-Conditioned-Action-Adapter/residual/) · [基准](https://lyan-x.github.io/Agent-Conditioned-Action-Adapter/benchmark/) · [论文](https://lyan-x.github.io/Agent-Conditioned-Action-Adapter/publications/) · [English](README.md)

ACAA 系列研究机器人智能体如何将上下文传递给连续动作策略。原始 ACAA 使用选定的智能体状态指导学习式航点策略，并由共享控制器执行。Residual 公开页介绍保留语言路径的研究构想，详细制品仍为私有。

## 主要发现

- Task 0 的四层隐藏状态在工具与历史上下文中均为 18/20 配对成功。完整文本分别为 19/20 和 20/20。Task 1 的所有接口均为 0/20。
- OpenVLA-OFT 官方与集成评测均为 19/20。原始智能体语言为 1/20，事后规范化语言为 19/20。
- 四个筛选布局包含八条成功脚本专家示范。可见盘子的语言诊断为 1/2 单局成功、0/1 配对成功。

这些小规模开发实验尚未证明隐藏状态普遍优于完整语言。正式保留集继续封存。

## 证据与复现

[结论证据对照](research/project_page/CLAIM_EVIDENCE_MATRIX_G061.md) · [媒体来源](research/project_page/MEDIA_MANIFEST.json) · [高清回放核验](research/project_page/REPLAY_AUDIT_G061.md) · [Goal 03–05 报告](research/project_page/GOAL03_05_PUBLIC_REPORT.md) · [研究时间线](research/RESEARCH_TIMELINE.md)

[第二阶段技术报告](paper/Agent-Conditioned-Action-Adapter_stage2.pdf) · [引用文件](CITATION.cff) · [网站测试](docs/README.md)

视频包含脚本专家、冻结策略的补充 CPU 复现和选取的抽屉开发运行。回放核验说明了来源与限制。

## 署名与许可

网站参考 [Nerfies](https://nerfies.github.io/)，网站适配遵循 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。详见[网站署名](docs/ATTRIBUTION.md)。项目整体许可证尚未选择。
