# Goal 03 阶段报告与故障定位

记录日期为 2026-12-19 UTC。结论为 **PARTIAL / BLOCKED**。本轮完成了真实 Fast-RUA 语言复测、输入边界审计和本地回归。完整 Goal 03 尚未验收，原生训练后 OpenVLA-OFT 的闭环次数仍为 **0**。

## Windows 进程诊断

默认沙箱在本轮 2026-12-19 17:47:57 至 17:48:23 UTC 的复测中，以下命令均未创建子进程。

```text
cmd.exe /d /c ver
powershell.exe -NoProfile -NonInteractive -Command Get-Date
python --version
git --version

exec_command failed: CreateProcess { message: "Rejected(\"Failed to create unified exec process: helper_unknown_error: setup refresh had errors\")" }
```

同一错误也出现在项目目录、项目的 `.tmp` 目录和 Windows System32 工作目录。工具仅返回 `helper_unknown_error`，没有提供 Windows 数字错误码。同一 Codex 线程中最早可查的失败记录位于 2026-12-15 21:01:01 至 22:11:06 UTC 的对话轮次。该条目执行 `pwsh.exe -Command Get-Location`，工具返回 `Failed to create unified exec process: helper_unknown_error: setup refresh had errors`，工具退出值为 -1。条目没有逐命令时间戳，无法精确确定首次发生时刻。原始命令和工具输出保存在个人私有诊断记录中。以上 12 月 19 日的时间为本轮复现范围。

2026-12-19 17:48:23 UTC，经过授权的主机执行环境中四项命令分别退出 0。Windows 版本为 10.0.22631.6199，Python 为 3.9.13，Git 为 2.45.1.windows.1，PowerShell 成功返回时间。17:50:26 UTC，两个个人项目目录均通过独占新建并删除临时空文件的探针。C 盘与 D 盘分别剩余 23,021,707,264 和 4,273,590,272 字节。

这些证据说明主机进程可以启动，个人目录在该授权环境下可写，默认沙箱辅助层仍然失败。尚未确定辅助层内部原因，也未验证沙箱身份的目录权限。当前磁盘余量足够完成这些小型探针，不能容纳完整联合检查点。

## 真实研究结果

预登记的图像方向对齐实验使用 Fast-RUA-4B-SFT，完成 144 次真实生成，覆盖抓放、抽屉、推移和 C1/C3/C5。G 为普通语言提示，G+ 为保留约束提示。两组各 72 次，表中计数均为同一开发样本上的旧输入与对齐输入。

| 指标 | G 旧 → 对齐 | G+ 旧 → 对齐 |
|---|---:|---:|
| 语义完整 | 51/72 → 54/72 | 51/72 → 56/72 |
| 工具链无错误 | 38/72 → 44/72 | 44/72 → 44/72 |
| 语义完整且工具链无错误 | 26/72 → 35/72 | 31/72 → 36/72 |
| 两个目标均语义完整 | 21/36 → 22/36 | 19/36 → 24/36 |
| 两个目标均完整且工具链无错误 | 9/36 → 13/36 | 9/36 → 14/36 |

四个开发种子跨技能和模板共享，共有 12 张技能场景图像。语义评分包含事后人工复核，不能据此推断独立场景泛化、机器人成功率或接口优势。对齐与旧输入的比较仅用于诊断图像方向影响。详见 [协议](PAIRED_ALIGNED_S2_PROTOCOL_001.json)、[结果](PAIRED_ALIGNED_S2_RESULTS_001.json)、[评分](PAIRED_ALIGNED_S2_SEMANTICS_001.json)和[原始记录](runs/g03_20261219_paired_aligned_readonly_004.jsonl)。[运行审计](PAIRED_ALIGNED_RUNTIME_AUDIT_001.json)保留了两次启动失败、只读运行和资源信息。

官方主视角处理器审计覆盖 432 条输入，F/T 在 72/72 个案例中的词元一致。双视角边界复测处理 432 条输入，24 次场景恢复和 12 对场景在本次复测中匹配已冻结记录。首次双视角重放有一次腕部图像哈希不匹配，已保留失败记录。输入审计在模型前向前停止，图像缩放使用 OpenCV INTER_AREA 替代路径，尚未验证官方 TensorFlow 数值等价。参见[处理器审计](PAIRED_ALIGNED_PROCESSOR_AUDIT_001.json)、[首次重放](PAIRED_DUAL_REPLAY_RESULTS_001.json)、[复测审计](PAIRED_DUAL_INPUT_AUDIT_002.json)。

## 工程与资源边界

完整联合权重锁定 20 个文件，合计 15,454,700,101 字节。个人项目库存未找到骨干分片。[本地库存](LOCAL_CHECKPOINT_INVENTORY_001.json)与[资源后检](RESOURCE_ALIGNED_POSTFLIGHT_001.json)记录了检查范围。两个授权项目的合计用量为 20,267,381,306 字节，保留额度 1,190,000,000 字节后，20 GiB 上限内仅剩 17,455,174 字节。部署权重至少还需增加 15,437,244,927 字节额度，环境和输出另计。服务器文件系统空闲值为 51,041,058,816 字节，属于共享瞬时读数。

本轮未下载权重，未启动新增服务器写入任务。真实 S2 运行使用一张经核验的空闲 RTX 4090，模型以只读方式运行，输出返回本地。没有操作对等项目内容或进程。继续保留服务器存储保护，未开启正式保留集。要运行训练后 S1，需要单独授权新增额度及权重获取方式，并先确认实际可用空间，或提供已获授权的现有检查点只读位置。

## 本地复核

在已配置的 CPU 环境中，从仓库根目录设置 `PYTHONPATH=src`，使用 `python -B` 运行下列模块。依赖和数据准备见 [复现说明](REPRODUCTION.md)。

```text
python -B -m acaa_goal03.paired_aligned_analysis --verify
python -B -m acaa_goal03.verify_aligned_processor --verify research/goal03_language/PAIRED_ALIGNED_PROCESSOR_AUDIT_001.json
python -B -m acaa_goal03.verify_dual_input --verify research/goal03_language/PAIRED_DUAL_INPUT_AUDIT_002.json
python -B -m unittest discover -s tests
```

本轮全量回归为 313 项，6 项跳过，无失败。后续先修复或由本机恢复默认沙箱进程启动，再按授权条件部署锁定的 S1，完成 B0/B1 原生回归及上下文闭环对照。现有报告和测试无法替代这些实验。

## Personal Learning Review

知识点包括输入协议与实际动作证据的区别、配对样本共享种子的统计依赖、视觉预处理数值差异、以及模型权重与运行产物的容量核算。核心源码为 [paired_aligned_analysis.py](../../src/acaa_goal03/paired_aligned_analysis.py)、[verify_dual_input.py](../../src/acaa_goal03/verify_dual_input.py) 和 [paired_dual_input_audit_v2.py](../../src/acaa_goal03/paired_dual_input_audit_v2.py)。

面试练习可讨论以下问题。

1. 为什么 144 次生成不能视为 144 个独立场景？
2. 为什么输入词元一致仍不足以证明闭环动作一致？
3. 腕部图像重放不匹配时，如何保留证据并定义可比较样本？

独立练习为选择一个配对场景，核对文本、双视角和本体状态的哈希，再说明该记录能够支持的结论范围。


## 共享种子不确定性补充

[配对统计](PAIRED_ALIGNED_UNCERTAINTY_001.json)比较对齐与原始图像输入。按相同技能、种子、任务族、目标变体及提示匹配。以四个共享种子为块，保留块内全部技能与模板，枚举 256 个有放回重采样，报告百分位区间。计算复用 `paired_aligned_analysis.summarize` 的校验与 `paired_text_uncertainty.summarize_blocks` 的统计。双目标指标要求两个变体均通过。

| 语义完整且工具链无错误 | 对齐与原始 | 差值及描述性 95% 区间 |
|---|---:|---:|
| G 单条 | 35/72 与 26/72 | +12.50 pp [6.94, 19.44] |
| G 双目标 | 13/36 与 9/36 | +11.11 pp [11.11, 11.11] |
| G+ 单条 | 36/72 与 31/72 | +6.94 pp [-2.78, 20.83] |
| G+ 双目标 | 14/36 与 9/36 | +13.89 pp [2.78, 27.78] |

G 双目标区间退化来自四个块的差值相同。仅四个共享种子且语义评分为事后复核，区间可能不稳定，不能用于独立场景泛化或机器人成功率的推断。工具步骤仍有提示引导，自主选择工具的能力尚未验证。


## 现有环境复用审计

[现有解释器包版本](S2_ENV_REUSE_AUDIT_001.json)和[个人项目环境清点](OWN_ENV_INVENTORY_001.json)均来自只读、禁网进程。个人项目只发现一套 site-packages，未发生遍历错误。其 torch 2.7.1、torchvision 0.22.1、tokenizers 0.22.2 与 [固定上游依赖](https://github.com/moojink/openvla-oft/blob/e4287e94541f459edc4feabc4e181f537cd569a8/pyproject.toml)不一致。timm、peft、diffusers、robosuite 和 TensorFlow 未发现。未取得 Transformers 的安装源提交信息。

当前环境未经修改，不能视为已验证可复用。额外 16 GiB 额度在扣除权重后仅约余 1.62 GiB，完整隔离环境和运行输出的真实需求尚未测量。须先核定依赖及解包空间，再按用户批准的总额度和实际磁盘余量决定是否部署。
