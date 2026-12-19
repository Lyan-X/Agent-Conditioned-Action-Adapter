# 配对语言输入的官方 OpenVLA 处理器审计

[预登记协议](PAIRED_PROCESSOR_PROTOCOL_001.json)在执行前锁定了源码、模型身份、72 个开发案例及其输入。使用官方联合检查点的处理器资产和实际捕获的主视角图像，在 CPU 上对 U、F、T、C、G、G+ 各处理 72 条，共 432 条。每条分别调用原始处理器和审计封装。

| 输入 | 条数 | 词元数中位数 | 范围 | 截断或词元不匹配 |
|---|---:|---:|---:|---:|
| U | 72 | 21 | 17–21 | 0 |
| F | 72 | 25.5 | 23–33 | 0 |
| T | 72 | 25.5 | 23–33 | 0 |
| C | 72 | 68 | 63–141 | 0 |
| G | 72 | 24 | 20–36 | 0 |
| G+ | 72 | 24 | 20–31 | 0 |

432/432 条的原始与封装输出在词元、注意力掩码和像素张量上相同。F/T 在 72/72 个案例的词元哈希一致。24 个图像文件对应 12 个不同的 PNG 哈希和 12 个不同的处理后像素哈希。每个案例内各文本组共用同一主视角。

[逐条记录](runs/g03_20261219_paired_processor_001.jsonl) · [处理结果](PAIRED_PROCESSOR_RESULTS_001.json) · [独立复算](PAIRED_PROCESSOR_AUDIT_001.json)

这项检查没有腕部图像、本体输入或模型前向。词元长度不能换算成首次动作延迟，处理器一致性也不能说明机器人能够完成任务。完整 7B 闭环仍未运行。

~~~text
python -B -m acaa_goal03.verify_paired_processor --verify research/goal03_language/PAIRED_PROCESSOR_AUDIT_001.json
~~~

执行审计需已有锁定资产、固定源码和隔离 CPU 环境，使用新缓存目录及新输出路径。命令参数见 `python -B -m acaa_goal03.paired_processor_audit --help`。
