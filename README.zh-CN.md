# Agent-Conditioned Action Adapter（ACAA）

[学术主页](https://lyan-x.github.io/Agent-Conditioned-Action-Adapter/) · [英文 README](README.md) · [阶段技术报告](paper/Agent-Conditioned-Action-Adapter_stage2.pdf) · [公开证据索引](research/project_page/EVIDENCE_INDEX.md)

ACAA 研究机器人智能体的工具交互和历史上下文如何影响连续动作策略。我们在相同初态下改变合法上下文，测量目标选择、空间接地和动作执行。

[![相同初态与两条真实专家轨迹](docs/assets/images/paired-overview.png)](https://lyan-x.github.io/Agent-Conditioned-Action-Adapter/#benchmark)

## 主要发现

- 第一阶段在 Task 0 的受控条件下，四层隐藏状态的工具和历史配对成功均为 18/20。完整文本分别为 19/20 和 20/20。Task 1 的所有接口配对成功均为 0/20。
- 第二阶段区分信息可解码、策略利用、视觉空间接地和执行。工具返回片段在所测扰动下稳定，简单对照取得相同表现。跨布局迁移仍有困难。
- OpenVLA-OFT 官方和集成评测各为 19/20。原始生成语言为 1/20，事后格式规范化为 19/20。格式处理无法修复语义错误。
- Goal 05 的四个开发布局包含八条成功的脚本专家示范。两个布局用于训练，两个用于开发验证。完整人工语言在一个可见盘子布局中成功 1/2，配对成功 0/1。

这些结果尚未证明隐藏状态普遍优于完整文本，也未验证自由形式推理迁移或真实机器人表现。

## 方法与证据

原始 ACAA 选取冻结 Fast-RUA 在真实工具返回后的隐藏状态，与当前视觉及本体状态共同输入学习式航点策略。共享控制器将航点转换成连续动作。OpenVLA-OFT 语言基线单独评测。

- [第一阶段结果](research/STAGE1_RESULTS.md)
- [第二阶段验收](research/stage2/ACCEPTANCE.md)
- [Goal 03–05 公开研究总结](research/project_page/GOAL03_05_PUBLIC_REPORT.md)
- [结论与证据对应表](research/project_page/CLAIM_EVIDENCE_MATRIX.md)
- [媒体来源和校验](research/project_page/MEDIA_MANIFEST.json)
- [复现说明](research/REPRODUCTION.md)

## 公开范围与许可

专家视频来自冻结轨迹的真实仿真回放。正式测试集保持封存。原始私有轨迹、模型权重和独立 Residual 项目的私有实现未发布。网页适配参考 [Nerfies](https://nerfies.github.io/)，署名及网页许可见 [网页致谢](docs/ATTRIBUTION.md)。项目整体许可证尚未选择。第三方资产保留各自条款。

引用相应版本请使用 [CITATION.cff](CITATION.cff)。
