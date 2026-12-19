# 程序场景初始关系诊断

[原始捕获](figures/procedural_context_008/manifest.json)保留四个布局。任务 3、5、7 的目标初始关系和配对输入核查通过。任务 6 的碗与区域关系未通过。该门槛只检查目标关系，其他初始谓词仍可能为假。

[几何分解](figures/procedural_geometry_diag_014.json)复现了四个布局的稳定状态及原生谓词。任务 6 的目标在原生区域坐标系中的第一轴偏移约 -0.013901 米，区域半宽为 0.010 米。第二轴、高度和接触检查通过。其余七个目标关系的分解与原生判断一致。

[内存干预](figures/procedural_region_intervention_015.json)在同一个保留状态上比较三个条件，干预后各运行十步稳定。

| 条件 | 目标关系即时 | 稳定后 |
|---|---|---|
| 不移动 | False | False |
| 第一轴向内移动 6 毫米 | True | True |
| 第二轴移动 6 毫米 | False | False |

向内移动后，饼干与其区域的另一项初始关系仍为 False。干预仅解释这个目标谓词的几何敏感性，不能证明整个场景有效，也不能证明生成器为何产生该偏移。原始文件未修改，干预场景未加入任何正式评估。

两份执行时协议因 Windows 换行与 Git 规范化版本的原始哈希不同。执行字节保存在 `PROCEDURAL_LANGUAGE_DIAG_EXECUTED_PROTOCOL.json` 和 `PROCEDURAL_GEOMETRY_DIAG_EXECUTED_PROTOCOL.json`。两者的 JSON 内容分别与运行前提交的协议一致。使用执行快照可复核原始哈希。
