# ACAA Goal 03 阶段科研与工程验收

验收日期为 2026-12-18。结论为 **PARTIAL / BLOCKED**。本报告记录阶段进展，完整 Goal 尚未通过验收。

## 验收范围

独立分支 `research/acaa-g03-language-v2` 以 Stage 2 冻结提交 `90ee764693076b77e49fe9b0a08ce51b7c57fd2f` 为基线。未使用 VLA-Adapter 的模型、权重或训练配方。保留 Stage 2 历史及全部失败记录。只创建本地提交，未推送或投稿。没有修改 ACAA-Residual 的工作目录、协议或进程。

| 项目 | 结论 | 证据与限制 |
|---|---|---|
| 模型与接口锁定 | PASS | [官方模型审计](MODEL_AUDIT.md)与[联合检查点锁](openvla_model_lock.json)记录单一权重身份 |
| S1 薄封装和统计代码 | 部分通过 | 62 项本地测试通过。官方处理器、动作头和本体投影器已分别验证，完整 7B 骨干及闭环一致性尚未验证 |
| B0/B1 标准能力保持 | BLOCKED | 计划各 20 局，真实 OpenVLA 闭环 0 局 |
| 上下文必要性 | PARTIAL | [任务注册](candidate_registry.json)及程序候选状态完成，尚未取得 S1 配对成功率 |
| F/T/G/G+/C 闭环比较 | BLOCKED | 文字及查表诊断已完成，所有 S1 对照均未运行 |
| S2 能力 | PARTIAL | [真实生成与工具记录](CROSS_SKILL_S2_REPORT.md)覆盖文本和视觉条件，工具调用受提示引导 |
| 跨物理技能 | PARTIAL | [冻结 CPU 诊断](CROSS_SKILL_CPU_PROTOCOL.md)有 18 局，使用特权控制，推移 0/3 对通过 |
| 正式保留集 | 未开启 | 候选布局尚缺完整排除审计和独立配对专家验证 |
| 复现与交付 | PASS | [复现说明](REPRODUCTION.md)、[接口契约](INTERFACE_CONTRACT.md)、原始记录、校验与本地提交齐备 |

## 科研判断

1. 原生 OpenVLA 在本研究环境中的成功率未知。任何官方论文成绩都不能作为本项目实测。
2. 正确文本送入同一 VLA 后的失败阶段未知。特权 CPU 控制器验证了部分物理可行性，不能替代 F 组。
3. Fast-RUA 的文字和工具调用存在实际遗漏、错误目标及无效调用。在三种技能的小型符号测试中，文本条件 G/G+ 各有 10/18 条完整，视觉条件各有 12/18 条完整。要求工具序列合法后，视觉仅 8/18 和 7/18。每种技能只有一张图，评分为事后人工审查。
4. 确定性工具转述在 12/12 个符号输入上正确还原字段。它为后续 T 组提供强对照，尚无执行结果。Agent 推理收益与隐藏状态优势均未得到验证。
5. [CPU 冻结结果](CROSS_SKILL_RESULTS.json)中抓放和抽屉各 3/3 对，推移 0/3 对。各对的初态一致，样本很小，且控制器直接读取物理真值。开发期推移修改均保留，未替换冻结结果。

## 资源与真实性

两项目最近只读用量合计 20,267,381,306 字节。按既有 20 GiB 上限和 1,190,000,000 字节预留，剩余 17,455,174 字节。锁定的联合模型 20 个必需文件共 15,454,700,101 字节。至少需要新增约 14.38 GiB 项目额度，另加隔离环境、输出和增长空间。服务器文件系统此次剩余 547,135,488 字节，需另行核实实际可用容量。

两次跨技能 S2 运行各用一张通过物理映射检查的空闲 4090。模型生成时间分别合计 114.5 秒和 127.2 秒，均不包含全部端到端开销。GPU 使用后已退出。OpenVLA 显存、时延和成功率均未测量。未下载完整联合模型。已在 D 盘验证官方动作头和本体投影器，未使用付费资源，未调整其他进程。

## 后续决策

在现有预算内无法部署官方 S1。需要用户授权新增容量并确认文件系统空间，随后先运行 B0/B1 的 10 任务配对回归，再验证 F 和候选布局。通过初态、排除清单及配对专家核验后，固定真实 G/G+ 输出并运行 U/F/T/G/G+/C。只有取得 S1 证据后才比较闭环效果和决定是否引入更强 S2 或第二种 VLA。当前不建议按文字评分推断机器人成功率。

## 2026-12-18 组件与接口复核

[CPU 审计](OFT_CPU_AUDIT.md)验证了 180 条真实官方处理器输入和 40 对原始与封装处理器输出。官方动作头和本体投影器分别严格加载，使用合成输入通过有限值与形状检查。小型随机模型通过双视角接口冒烟测试。完整 7B 骨干未加载，真实 S1 闭环仍为 0 局。随机模型输出不构成科研性能证据。

## 2026-12-18 多工具编号复测

[预登记复测](S2_ID_GRID_REPORT.md)完成 48/48 条 Fast-RUA 输出。G 与 G+ 的语义完整率分别为 20/24、22/24，严格无错误工具链分别为 16/24、8/24。两组在排除错误调用后均恢复正确工具链 24/24。全部复用三张场景图，结果依赖同一场景，语义标签为事后审查。未进行 S1 闭环。

## 2026-12-18 loop and context follow-up

[Procedural loop integration](INTEGRATION_AND_SCENE_AUDIT.md) matched B0/B1 traces for a deterministic untrained policy in a real simulator. The resize was an OpenCV substitute. The official 7B policy and official initial states were not loaded. This is an engineering check only.

[Format intervention](S2_FORMAT_GRID_REPORT.md) improved strict lookup chains from 24/48 to 48/48 while post-hoc complete text fell from 42/48 to 32/48. The same three images were reused. There are still zero OpenVLA closed-loop episodes and no measured G−T or G−C success differences.

The [public template audit](SCENE_TEMPLATE_AUDIT.json) found shared objects and regions across all 20 compared task pairs. Independent realized scenes and full exclusions remain unverified. The overall conclusion remains **PARTIAL / BLOCKED**.

## 2026-12-19 标准语言与候选任务补充

总体仍为 **PARTIAL / BLOCKED**。标准任务 20 个初态的 RGB 同机重放全部匹配。G 与 G+ 各完成 20 条真实语言输出，各有 15 条忠实转述和 5 条增加细节，原始工具记录均匹配。参见[配对结果](STANDARD_S2_PAIRED_RESULTS.json)与[报告](STANDARD_S2_REPORT.md)。

[八类任务候选](CONTEXT_SUITE_REPORT.md)仅完成符号配对和过程评分测试，正式保留集继续封存。原生 OpenVLA B0/B1、语言基线与 F/T/G/G+/C 的真实闭环仍为 0 局。没有可用于比较接口机器人成功率的证据。

## 2026-12-19 symbolic S2 diagnostic

The [eight-family diagnostic](CONTEXT_S2_REPORT.md) ran 32 actual Fast-RUA generations with tool calls. G and G+ produced 12/16 and 10/16 complete instructions under the post-hoc rubric. The sample shares one symbolic scene. No S1 rollout was run. Overall status remains **PARTIAL / BLOCKED**.

## 2026-12-19 process feasibility

The [privileged CPU probe](PROCESS_CPU_REPORT.md) completed 18 original, diagnostic and intervention episodes. Height constraints passed 4/4. The original route variants passed 2/4, with two via timeouts. Wider waypoint tolerance recovered the observed cases. Two new development seeds gave 1/2 paired success. This does not establish learned-policy performance. Native OpenVLA closed-loop runs remain unperformed.

## 2026-12-19 多场景配对与信息充分对照

[配对报告](PAIRED_CONTEXT_REPORT.md)记录 12 组状态、RGB 和本体输入一致的开发场景。24 次特权物理对照中，抓放、抽屉、推移分别有 6/8、8/8、4/8 次成功。对应成对成功为 3/4、4/4、2/4。六段 CPU 状态示意视频逐帧解码，重放结果与原始物理记录完全一致。

真实 Fast-RUA 在短句条件下完成 144 条生成。G 与 G+ 各有 51/72 条语义完整，兼具完整语义和干净工具链的分别为 26/72、31/72。信息充分匹配对照另完成 72 条生成，在相同两种子子集上，G/G+ 的完整文本由 25/36、25/36 变为 32/36、33/36。上述结果仅评价文字与工具。

首个配对协议在运行前已写入并锁定哈希，Git 提交发生于运行期间。匹配对照和视频协议在各自运行前已提交。四个种子跨技能共享，匹配子集是在先前结果可见后按固定种子顺序选取。不能据此宣称独立保留集泛化。

**总体验收仍为 PARTIAL / BLOCKED。** 原生 OpenVLA B0/B1 和 F/T/G/G+/C 闭环均为 0 局。物理特权控制和文本语义结果不能替代 S1。完整权重需新增至少 15,437,244,927 字节项目额度，另需环境和输出空间。服务器文件系统本次仅余 33,763,328 字节。见[资源后检](RESOURCE_POSTFLIGHT_20261219.json)。

## 2026-12-19 最终工程复核

全量测试运行 179 项，178 项通过，1 项跳过。较早的 [Goal 03 专项测试](runs/g03_20261219_final_fulltest_002.log)只覆盖 111 项。完整结果见[全量日志](runs/g03_20261219_final_fulltest_003.log)。[配对研究报告](PAIRED_CONTEXT_REPORT.md)记录了真实 S2、特权物理对照和局限。完整 Goal 仍未通过验收。

## 2026-12-19 备用模型资源复核

[官方 OpenPI 清单与现有缓存审计](OPENPI_FALLBACK_AUDIT.md)确认 π0.5-LIBERO 需 12,439,085,481 字节。授权项目内未找到匹配的检查点对象。按上一轮预留后余量计算，至少还需约 11.57 GiB，未计环境和输出。主模型锁保持不变。原生 S1 闭环仍未运行，整体状态仍为 **PARTIAL / BLOCKED**。

## 2026-12-19 补充验证

[新增证据](ADDITIONAL_DIAGNOSTICS.md)包括多种子物理验证、任务几何审计、抽屉平移与恢复修复，以及真实 Fast-RUA 组合工具实验。原生 S1 仍为 0 局，整体保持 **PARTIAL / BLOCKED**。

## 2026-12-19 CPU context integration

[The CPU smoke test](OFT_CONTEXT_CPU_SMOKE.md) exercised the official OFT action path with a random tiny model in a procedural simulator. F/T produced identical traces over eight control steps. Both timed out. This adds no trained S1 performance evidence.

## 2026-12-19 paired reset audit

[Twenty-four procedural restorations](RESET_REPRO_AUDIT.md) matched both raw camera views, proprioception, simulator state and model body positions in all six tested groups. Official initial states remain untested.

## 2026-12-19 最新验收增补

结论仍为 **PARTIAL / BLOCKED**。新增 [48 次真实语言生成](PROCEDURAL_LANGUAGE_REPORT.md)，G 与 G+ 的完整文本分别为 22/24、23/24。此处包含一个原生目标关系失败的诊断布局。另有[几何干预](PROCEDURAL_GEOMETRY_REPORT.md)验证该目标谓词对区域第一轴偏移敏感，其他初始关系仍有失败。正式 B0/B1 与上下文闭环均为 0 局。没有取得原生 7B 成功率或文本到动作差距。

最新资源后检中服务器文件系统剩余 33,189,888 字节。按历史预留计算，完整权重至少还需新增 15,437,244,927 字节项目额度，另需环境、输出及并行增长空间。未扩容、未部署完整权重。正式保留集未开启。

## 2026-12-19 native loop diagnostic

[The ten-task random-model CPU smoke](OFT_NATIVE_LOOP_PARITY_REPORT.md) matched 9/10 pairs. Task 2 had an initial-observation mismatch. Nine reset repetitions and two counterbalanced replay pairs did not reproduce it. The original failure remains unresolved. A strict offline B0/B1 audit is available. Trained S1 episodes remain at zero and the overall verdict remains **PARTIAL / BLOCKED**.

## 2026-12-19 constraint-language comparison

[The 32-generation comparison](CONSTRAINT_S2_REPORT.md) found 8/8 completed and canonical tool chains for each arm in each of C7 and C8. Both G+ and G++ omitted all numeric bounds and units. These are shared symbolic templates. No trained S1 episode was run. The complete Goal remains **PARTIAL / BLOCKED**.

## 2026-12-19 configured cache audit

[The exact public checkpoint cache check](CONFIGURED_CACHE_CHECK_002.json) found no matching OpenVLA or OpenPI files in the configured caches. This metadata-only check cannot establish what exists outside those locations. The trained S1 matrix remains unrun.

## 2026-12-19 additional language review

[The one-pass review](CONSTRAINT_REVIEW_REPORT.md) recovered numeric strings and units in 16/16 previously observed symbolic cases. Route outputs still lacked explicit XY labels. The extra pass adds compute and no S1 rollout was performed. Overall status remains **PARTIAL / BLOCKED**.

## 2026-12-19 full regression recovery

After disk space recovered, the unfiltered local suite ran 247 tests with one skip and no failures or errors. See [full regression](FULL_REGRESSION_022.json). The earlier disk-exhaustion failure remains recorded. Native S1 evaluation is still unrun.

## 2026-12-19 新数值符号压力测试

[压力测试](CONSTRAINT_STRESS_REPORT.md)在 16 个预登记开发样例上完成真实 Fast-RUA 调用和一次额外校对。C7 的词面联合通过率为 8/8 → 8/8，C8 为 0/8 → 7/8。C8 校对输出的数值顺序均匹配，但均缺少显式轴标签，一例缺单位。额外模型时间为 31.81 秒。任务措辞、目标组合和数值同时变化，无法独立归因。所有机器人闭环结果仍未运行。总体结论保持 PARTIAL / BLOCKED。

## 2026-12-19 共享种子统计与自身容量复核

[配对不确定性复核](PAIRED_TEXT_UNCERTAINTY_REPORT.md)按四个共享种子重采样。G 与 G+ 单条完整均为 51/72，双目标完整且工具无错误均为 9/36。区间为事后开发集描述，不代表机器人表现。

[自身容量下界](RESOURCE_OWN_REPORT.md)只读核实自身项目。双目录复核因自动审批对对等目录元数据的风险提示而未执行，已请求单独授权。即使忽略对等项目，完整检查点仍至少需要约 12.55 GiB 新额度，另需环境和输出空间。训练后 S1 闭环仍为 0 局，整体保持 **PARTIAL / BLOCKED**。

[最终完整回归](FULL_REGRESSION_025.json)通过 256 项测试，跳过 1 项。先前的回归记录保留。

## 2026-12-19 配对文本的官方处理器审计

[CPU 审计](PAIRED_PROCESSOR_REPORT.md)处理了 432 条真实及对照文本，全部与原始处理器一致，未发现截断。F/T 的词元在 72/72 个案例一致。24 个图像文件对应 12 个不同的处理后图像。仅检查主视角输入，尚无训练后 S1 前向或闭环证据。

[最终完整回归](FULL_REGRESSION_026.json)通过 259 项测试，跳过 1 项。

## 2026-12-19 双视角方向复核

[恢复审计](PAIRED_VIEW_REPORT.md)发现旧 S2 主视角与官方 OpenVLA 主视角相差水平翻转。24/24 次复现旧状态，12/12 对官方双视角与本体一致。旧结果保留，需对齐图像后重新评估 S2。训练后 S1 仍未运行。

[完整回归](FULL_REGRESSION_027.json)通过 260 项，跳过 1 项。


## 2026-12-19 aligned input and Windows diagnostics

结论仍为 **PARTIAL / BLOCKED**。新增真实 S2 对齐复测和 CPU 双视角输入审计，完整训练后 S1 闭环仍为 0 局。诊断证据、复现命令及资源边界见[阶段报告](GOAL03_ALIGNED_STAGE_REPORT_001.md)。
